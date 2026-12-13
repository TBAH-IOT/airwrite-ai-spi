"""Deterministic Engine 4 dry-run. Fixture decisions, no camera/model/hardware."""
from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from .protocol import DryTransport,load_config
from .spi_engine import SpiEngine


def run_demo(config_path,output):
    config=load_config(config_path)
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    run_id=uuid.uuid4().hex
    journal=output.parent/f'spi-demo-{run_id}.sqlite3'
    now=[10.]
    bus=DryTransport(verbose=False)
    engine=SpiEngine(config,bus,journal,'fixture',clock=lambda:now[0],background=False)
    decisions=[]
    def context(target='demo-A'):
        return engine.observe(target,now[0],now[0]+.4,authorized=True,owner_verified=True)
    def submit(sample,label,accepted=True,ticket=None):
        p={'sample_id':f'{run_id}-{sample}','quality_ok':True,'models':{'fixture':{
            'label':label,'accepted':accepted,'decision_label':label if accepted else 'UNKNOWN',
            'command_candidate':label if accepted else None,'checkpoint_sha256':'fixture-not-a-model'}}}
        result=engine.submit_prediction(p,'demo-A',ticket)
        decisions.append(result)
    try:
        for i,label in enumerate(('S','G','R','T')):
            now[0]=10.+i*.1
            ticket=context();engine.tick();submit(label,label,ticket=ticket)
        submit('T','T',ticket=ticket)  # Same completed sample: never a second TX.
        submit('unknown','UNKNOWN',False,ticket=ticket)
        now[0]+=.1;ticket=context();submit('new-S','S',ticket=ticket)
        engine.observe(None,now[0],now[0],authorized=False,owner_verified=False)
        submit('unauthorized','G',ticket=ticket)
        now[0]+=.1;ticket=context();engine.tick()
        now[0]+=.3;engine.tick()  # No frame/status call refreshes this lease.
    finally:engine.close()
    status=engine.status()
    report={'schema':'airwrite-spi-demo-v1','mode':'dry_run','fixture_decisions':True,
        'physical_hardware_tested':False,'journal':str(journal),
        'decisions':decisions,'frames_hex':[packet.hex(' ').upper() for packet in bus.sent],
        'counts':status['counts'],'checks':{
            'binary_two_bytes':all(len(packet)==2 for packet in bus.sent),
            'four_commands':all(d['outcome']=='simulated' for d in decisions[:4]),
            'duplicate_blocked':decisions[4]['outcome']=='duplicate',
            'unknown_rejected':decisions[5]['outcome']=='rejected',
            'new_same_letter_allowed':decisions[6]['outcome']=='simulated',
            'unauthorized_rejected':decisions[7]['outcome']=='rejected',
            'expiry_stops':any(e['reason']=='context_expired' for e in status['events']),
            'shutdown_stop':bus.sent[-1]==bytes.fromhex(config['control']['stop'])}}
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if not all(report['checks'].values()):raise RuntimeError('SPI demo verification failed')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='config/reference.json')
    parser.add_argument('--output',default='runs/spi/demo.json')
    args=parser.parse_args()
    result=run_demo(args.config,args.output)
    print(json.dumps({'mode':result['mode'],'checks':result['checks'],'report':args.output},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
