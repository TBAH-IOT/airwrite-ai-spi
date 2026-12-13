"""Replay four archived trajectories through actual classifiers -> SPI dry-run.

Integration regression only: these are old samples, not new camera accuracy.
Uses an explicit test clock and a separate journal, never the live-eval store.
"""
import hashlib
import json
import uuid
from pathlib import Path

from airwrite.collection.core import Drawing
from airwrite.protocol import DryTransport,load_config
from airwrite.recognition import DrawingRecognizer
from airwrite.spi_engine import SpiEngine


def digest_data():
    digest=hashlib.sha256()
    paths=sorted(p for p in Path('data/raw').rglob('*') if p.suffix in ('.png','.json'))
    for path in paths:
        digest.update(path.as_posix().encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {'files':len(paths),'sha256':digest.hexdigest()}


def main():
    output=Path('reports/spi');output.mkdir(parents=True,exist_ok=True)
    before=digest_data()
    settings=json.loads(Path('config/recognition.json').read_text(encoding='utf-8'))
    recognizer=DrawingRecognizer(settings['models'],settings['device'],settings['threads'])
    config=load_config('config/reference.json')
    bus=DryTransport(verbose=False)
    engine=SpiEngine(config,bus,output/f'model-regression-{uuid.uuid4().hex}.sqlite3',
        settings['primary_model'],clock=lambda:10.,background=False)
    rows=[]
    try:
        for label in ('S','G','R','T'):
            path=sorted(Path('data/raw',label).glob('*.json'))[0]
            meta=json.loads(path.read_text(encoding='utf-8'))
            strokes=tuple(tuple(tuple(p) for p in stroke) for stroke in meta['strokes'])
            sample=Drawing(meta['id'],'regression-A',tuple(meta['frame_size']),meta['duration'],
                strokes,(),meta.get('quality',{}),True,(),0)
            ticket=engine.observe(sample.target_id,10.,10.4,authorized=True,owner_verified=True)
            result=recognizer.recognize(sample)
            decision=engine.submit_prediction(result,sample.target_id,ticket)
            duplicate=engine.submit_prediction(result,sample.target_id,ticket)
            rows.append({'source':str(path),'expected_label':label,'sample_id':sample.sample_id,
                'primary_model':result['models'][settings['primary_model']],
                'dispatch':decision,'duplicate_outcome':duplicate['outcome']})
        sample=Drawing(str(uuid.uuid4()),'regression-A',(640,480),1.,
            (tuple((.1+i*.01,.3) for i in range(20)),),(),{},True,(),0)
        ticket=engine.observe(sample.target_id,10.,10.4,authorized=True,owner_verified=True)
        result=recognizer.recognize(sample)
        rejected=engine.submit_prediction(result,sample.target_id,ticket)
    finally:engine.close()
    after=digest_data()
    report={'schema':'airwrite-spi-model-integration-v1','mode':'dry_run',
        'archived_samples_not_new_accuracy':True,'synthetic_clock':True,'physical_hardware_tested':False,
        'models':recognizer.descriptions(),'samples':rows,
        'single_line':{'prediction':result,'dispatch':rejected},
        'data_before':before,'data_after':after,'data_unchanged':before==after,
        'frames_hex':[p.hex(' ').upper() for p in bus.sent],
        'checks':{'four_known_dispatches':all(r['dispatch']['outcome']=='simulated' and
            r['dispatch']['label']==r['expected_label'] for r in rows),
            'duplicates_blocked':all(r['duplicate_outcome']=='duplicate' for r in rows),
            'single_line_rejected':rejected['outcome']=='rejected',
            'binary_two_bytes':all(len(p)==2 for p in bus.sent),'data_unchanged':before==after}}
    (output/'model_integration.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report['checks'],ensure_ascii=False))
    if not all(report['checks'].values()):raise RuntimeError('Integration regression failed')


if __name__=='__main__':main()
