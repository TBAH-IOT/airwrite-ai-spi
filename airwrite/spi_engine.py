"""Engine 4: trusted model decisions -> two-byte SPI transactions.

The worker never reads a camera/model. A short, explicitly refreshed context
lease bounds heartbeat lifetime. The durable claim precedes the bus call, so
an uncertain transfer is never automatically retried, including after restart.
This is at-most-once TX attempt, not proof that a receiver executed a command.
"""
from __future__ import annotations

import copy
import json
import math
import sqlite3
import threading
import time
from pathlib import Path

from .protocol import encode, require_hardware_config, validate_config, word


class SpiJournal:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS decisions (sample_id TEXT PRIMARY KEY, payload TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS transmissions (seq INTEGER PRIMARY KEY, payload TEXT NOT NULL)')
        self.db.commit()

    def claim(self, row):
        with self.db:
            cursor = self.db.execute('INSERT OR IGNORE INTO decisions VALUES (?,?)',
                (row['sample_id'], json.dumps(row)))
        return cursor.rowcount == 1

    def finish(self, row):
        with self.db:
            self.db.execute('UPDATE decisions SET payload=? WHERE sample_id=?',
                (json.dumps(row), row['sample_id']))

    def transmission(self, row):
        with self.db:
            self.db.execute('INSERT INTO transmissions(payload) VALUES (?)', (json.dumps(row),))

    def close(self):
        self.db.close()


class SpiEngine:
    def __init__(self, config, transport, journal_path, primary_model,
                 mode='dry_run', clock=time.monotonic, background=True):
        self.config = copy.deepcopy(validate_config(config))
        if mode not in ('dry_run', 'spi'):
            raise ValueError('Unsupported SPI output mode')
        if (mode == 'spi') != bool(getattr(transport, 'physical', False)):
            raise ValueError('Output mode must match the transport')
        if mode == 'spi': require_hardware_config(config)
        self.transport, self.mode, self.primary_model, self.clock = transport, mode, primary_model, clock
        self.lock = threading.RLock()
        try:
            self.journal = SpiJournal(journal_path)
        except Exception:
            try: transport.send(word(config['control']['stop']))
            finally: transport.close()
            raise
        self.closed = False
        self.fault = None
        self.target = None
        self.deadline = None
        self.generation = 0
        self.last_capture = -math.inf
        self.last_heartbeat = -math.inf
        self.active = False
        self.last_decision = None
        self.last_command = None
        self.last_tx = None
        self.events = []
        self.counts = {'command': 0, 'stop': 0, 'heartbeat': 0, 'failed': 0}
        self.stop_event = threading.Event()
        self.worker = None
        self._transmit('stop', word(config['control']['stop']), 'startup')
        if background:
            self.worker = threading.Thread(target=self._work, name='airwrite-spi', daemon=True)
            self.worker.start()

    def _remember(self, row):
        self.events.append(row)
        self.events = self.events[-32:]

    def _fail(self, error):
        self.fault = f'{type(error).__name__}: {error}'
        self.deadline = None
        self.active = False
        self.generation += 1

    def _transmit(self, kind, code, reason, sample_id=None):
        now = self.clock()
        row = {'kind': kind, 'code': f'{code:04X}', 'bytes': list(encode(code)),
               'hex_bytes': encode(code).hex(' ').upper(), 'reason': reason,
               'sample_id': sample_id, 'target_id': self.target, 'mode': self.mode,
               'monotonic': now, 'unix_time': time.time(), 'ok': False}
        try:
            self.transport.send(code)
            row['ok'] = True
            self.journal.transmission(row)
        except Exception as error:
            row['error'] = f'{type(error).__name__}: {error}'
            self.counts['failed'] += 1
            self._fail(error)
            try: self.journal.transmission(row)
            except Exception: pass
            self.last_tx = row
            self._remember(row)
            if kind != 'stop':
                self._transmit('stop', word(self.config['control']['stop']), 'transport_fault')
            return False
        self.counts[kind] += 1
        self.last_tx = row
        if kind != 'heartbeat': self._remember(row)
        if kind == 'command': self.last_command = row
        return True

    def _revoke(self, reason, force=False):
        was_allowed = self.deadline is not None
        self.deadline = None
        self.generation += 1
        self.active = False
        if force or was_allowed:
            self._transmit('stop', word(self.config['control']['stop']), reason)

    def _fresh(self, now):
        return not self.closed and not self.fault and self.deadline is not None and now < self.deadline

    def observe(self, target_id, captured_at, valid_until, *, authorized, owner_verified,
                source='local_demo'):
        """Call only from the trusted server/provider, never browser auth fields.

        Timestamps must use this process's monotonic clock. No fresh observation
        means no heartbeat after the existing frame/auth lease expires.
        """
        with self.lock:
            if self.closed or self.fault: return None
            now = self.clock()
            self._expire(now)
            r = self.config['runtime']
            valid = (type(authorized) is bool and authorized and owner_verified is True
                and isinstance(target_id, str) and bool(target_id)
                and all(type(v) in (int, float) and math.isfinite(v) for v in (captured_at, valid_until))
                and 0 <= now-captured_at <= r['max_frame_age_ms']/1000
                and captured_at >= self.last_capture
                and now < valid_until <= captured_at+r['max_auth_lease_ms']/1000
                and (self.mode == 'dry_run' or source == 'team_provider'))
            if not valid:
                self._revoke('context_invalid')
                return None
            if self.target is not None and self.target != target_id:
                self._revoke('target_changed')
            if self.deadline is None: self.generation += 1
            self.target = target_id
            self.last_capture = captured_at
            self.deadline = min(valid_until, captured_at+r['max_frame_age_ms']/1000)
            return self.target, self.generation

    def _expire(self, now):
        if self.deadline is not None and now >= self.deadline:
            self._revoke('context_expired')

    def ticket(self, target_id):
        with self.lock:
            self._expire(self.clock())
            return (self.target, self.generation) if self._fresh(self.clock()) and target_id == self.target else None

    def tick(self):
        with self.lock:
            if self.closed or self.fault: return
            now = self.clock()
            self._expire(now)
            if self._fresh(now) and now-self.last_heartbeat >= self.config['runtime']['heartbeat_ms']/1000:
                if self._transmit('heartbeat', word(self.config['control']['heartbeat']), 'context_alive'):
                    self.last_heartbeat = self.clock()

    def submit_prediction(self, prediction, target_id, ticket):
        """Consume a completed UUID once. Only this engine's primary model drives TX."""
        with self.lock:
            if self.closed: return {'outcome': 'closed'}
            sample_id = prediction.get('sample_id')
            if not isinstance(sample_id, str) or not 1 <= len(sample_id) <= 128:
                raise ValueError('A completed sample ID is required')
            now = self.clock()
            self._expire(now)
            result = prediction.get('models', {}).get(self.primary_model, {})
            label = result.get('label')
            if self.fault: reason = 'fault_latched'
            elif not self._fresh(now): reason = 'context_unavailable'
            elif ticket is None or ticket != (self.target, self.generation) or target_id != self.target:
                reason = 'context_changed'
            elif prediction.get('quality_ok') is not True: reason = 'quality_rejected'
            elif not result: reason = 'primary_model_missing'
            elif (result.get('accepted') is not True or label not in self.config['commands']
                  or result.get('decision_label') != label or result.get('command_candidate') != label):
                reason = 'model_rejected'
            else: reason = None
            row = {'sample_id': sample_id, 'target_id': target_id, 'primary_model': self.primary_model,
                   'label': label, 'mode': self.mode, 'outcome': 'rejected' if reason else 'claimed',
                   'reason': reason, 'unix_time': time.time(), 'checkpoint_sha256': result.get('checkpoint_sha256')}
            try:
                if not self.journal.claim(row):
                    self.last_decision = {**row, 'outcome': 'duplicate', 'reason': 'already_consumed'}
                    return copy.deepcopy(self.last_decision)
                # A durable commit can be slow. Do not authorize TX using the
                # context check performed before that potentially blocking I/O.
                self._expire(self.clock())
                if reason is None and not self._fresh(self.clock()):
                    reason = 'fault_latched' if self.fault else 'context_unavailable'
                    row.update(outcome='rejected', reason=reason)
                if reason:
                    if self.active:
                        self.active = False
                        self._transmit('stop', word(self.config['control']['stop']), reason, sample_id)
                else:
                    code = word(self.config['commands'][label]['hex'])
                    ok = self._transmit('command', code, 'accepted_primary_model', sample_id)
                    self.active = ok
                    row.update(outcome=('simulated' if self.mode == 'dry_run' else 'tx_attempted') if ok else 'transport_error',
                               code=f'{code:04X}', hex_bytes=encode(code).hex(' ').upper(),
                               action=self.config['commands'][label]['action'])
                self.journal.finish(row)
            except Exception as error:
                self._fail(error)
                self._transmit('stop', word(self.config['control']['stop']), 'journal_fault')
                row.update(outcome='journal_error', reason=self.fault)
            self.last_decision = row
            return copy.deepcopy(row)

    def stop(self, reason='explicit_stop'):
        with self.lock:
            if not self.closed: self._revoke(reason, force=True)

    def status(self):
        with self.lock:
            return copy.deepcopy({'mode': self.mode, 'physical_output': self.mode == 'spi',
                'mapping_confirmed': self.config.get('mapping_confirmed') is True,
                'primary_model': self.primary_model, 'context_valid': self._fresh(self.clock()),
                'active_command': self.active, 'fault': self.fault, 'closed': self.closed,
                'heartbeat_ms': self.config['runtime']['heartbeat_ms'],
                'receiver_timeout_ms': self.config['runtime'].get('receiver_timeout_ms', 500),
                'mapping': self.config['commands'], 'control': self.config['control'],
                'counts': self.counts, 'last_decision': self.last_decision,
                'last_command': self.last_command, 'last_tx': self.last_tx, 'events': self.events[-8:]})

    def _work(self):
        while not self.stop_event.wait(.02):
            try: self.tick()
            except Exception as error:
                with self.lock:
                    self._fail(error)
                    self._transmit('stop', word(self.config['control']['stop']), 'worker_fault')
                break

    def close(self):
        self.stop_event.set()
        if self.worker and self.worker is not threading.current_thread(): self.worker.join(timeout=1)
        with self.lock:
            if self.closed: return
            try:
                self._revoke('shutdown', force=True)
            finally:
                self.closed = True
                try: self.transport.close()
                finally: self.journal.close()
