from __future__ import annotations

import json
import math
import re
import time
from collections import deque
from pathlib import Path

ACTIONS = {"forward", "reverse", "speed_up", "speed_down"}


def word(value: str) -> int:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{4}", value):
        raise ValueError("A command must be exactly four hexadecimal digits")
    return int(value, 16)


def encode(value: int) -> bytes:
    if type(value) is not int or not 0 <= value <= 0xFFFF:
        raise ValueError("Not a uint16")
    return value.to_bytes(2, "big")


def validate_config(config: dict) -> dict:
    if config["classes"] != ["S", "G", "R", "T", "UNKNOWN"]:
        raise ValueError("This reference classifier uses S,G,R,T,UNKNOWN in that order")
    if set(config["commands"]) != {"S", "G", "R", "T"}:
        raise ValueError("Exactly four letter commands are required")
    if {v["action"] for v in config["commands"].values()} != ACTIONS:
        raise ValueError("Map each action once")
    values = [word(v["hex"]) for v in config["commands"].values()]
    values += [word(config["control"][k]) for k in ("stop", "heartbeat")]
    if len(set(values)) != 6:
        raise ValueError("Letter, STOP and HEARTBEAT codes must all be distinct")
    s, r = config['spi'], config['runtime']
    if type(s['mode']) is not int or s['mode'] != 0 or type(s['hz']) is not int or not 10000 <= s['hz'] <= 100000:
        raise ValueError("Reference protocol requires mode 0, 10-100 kHz; hardware verification is pending")
    for field in ('bus', 'device'):
        if type(s[field]) is not int or s[field] < 0:
            raise ValueError('SPI bus/device must be nonnegative integers')
    for value in (s['gap_ms'], r['heartbeat_ms'], r['max_auth_lease_ms'],
                  r['max_frame_age_ms'], r.get('receiver_timeout_ms', 500)):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('SPI timings must be positive and finite')
    if s['gap_ms'] < 2 or s['gap_ms'] >= r['heartbeat_ms']:
        raise ValueError('Transfer gap must be >=2 ms and below heartbeat interval')
    if r['heartbeat_ms'] > 150 or r['heartbeat_ms'] * 3 > r.get('receiver_timeout_ms', 500):
        raise ValueError("Heartbeat must leave margin under the receiver timeout")
    if not 0 < r["max_auth_lease_ms"] <= 500 or r['max_frame_age_ms'] > 500:
        raise ValueError("Auth lease must be at most 500 ms")
    return config


def load_config(path: str | Path) -> dict:
    return validate_config(json.loads(Path(path).read_text(encoding="utf-8")))


def require_hardware_config(config: dict):
    validate_config(config)
    if (config.get('mapping_confirmed') is not True or
        config.get('control_codes_confirmed') is not True or
        config['spi'].get('hardware_confirmed') is not True):
        raise ValueError('Real SPI requires confirmed letter/control codes and verified SPI hardware settings')


class DryTransport:
    physical = False

    def __init__(self, verbose=True, history_limit=None):
        self.sent = [] if history_limit is None else deque(maxlen=history_limit)
        self.verbose = verbose

    def send(self, code: int):
        packet = encode(code)
        self.sent.append(packet)
        if self.verbose: print(f"DRY SPI TX {packet.hex(' ').upper()}")

    def close(self):
        pass


class SpiTransport:
    physical = True

    def __init__(self, config: dict):
        require_hardware_config(config)
        import spidev

        s = config["spi"]
        self.spi = spidev.SpiDev()
        try:
            self.spi.open(s["bus"], s["device"])
            self.spi.mode = s['mode']
            self.spi.max_speed_hz = s["hz"]
            self.spi.bits_per_word = 8
            self.spi.lsbfirst = False
            self.spi.no_cs = False
            self.spi.cshigh = False
        except Exception:
            self.spi.close()
            raise
        self.gap = max(0.002, s["gap_ms"] / 1000)
        self.last_tx = -1.0

    def send(self, code: int):
        wait = self.gap - (time.monotonic() - self.last_tx)
        if wait > 0:
            time.sleep(wait)
        # One transfer = one NSS-low window = exactly two bytes.
        self.spi.xfer2(list(encode(code)))
        self.last_tx = time.monotonic()

    def close(self):
        self.spi.close()
