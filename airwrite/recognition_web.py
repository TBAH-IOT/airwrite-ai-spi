"""Local camera recognition, paired live evaluation and SPI dry-run preview."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from .collection.cli import load_collection_config
from .collection.web import CollectorWeb,make_server
from .recognition import DrawingRecognizer,LiveEvaluationStore
from .vision import HandDetector
from .handsfree import HandsFreeControls
from .collection.core import DrawingRecorder
from .protocol import DryTransport,load_config
from .spi_engine import SpiEngine

ASSETS=Path(__file__).with_name('recognition_assets')


class RecognitionWeb(CollectorWeb):
    def __init__(self,config,recognizer,evaluation_directory,primary_model='full',
                 detector=None,training_directory='data/raw',handsfree_config=None,spi_engine=None,min_points=None):
        if spi_engine is not None and (spi_engine.mode!='dry_run' or spi_engine.primary_model!=primary_model):
            raise ValueError('Local webcam accepts only a dry-run engine with the same primary model')
        config=copy.deepcopy(config)
        if min_points is not None:
            if type(min_points) is not int or not 8<=min_points<=32:
                raise ValueError('Recognition requires at least 8 observed points')
            config['recorder']['min_points']=min_points
        super().__init__(config,training_directory,detector=detector)
        self.spi_engine=spi_engine
        self.mode='gesture'
        self.process_review_frames=True
        self.controls=HandsFreeControls(handsfree_config)
        self.recorder=DrawingRecorder(config['recorder'],config['camera']['max_frame_age_ms'],
            self.controls.c['tracking_bridge_ms'],self.controls.c['tracking_bridge_distance'])
        self.recognizer=recognizer
        self.evaluation=LiveEvaluationStore(evaluation_directory)
        self.primary_model=primary_model
        self.model_descriptions=recognizer.descriptions()
        if primary_model not in {m['id'] for m in self.model_descriptions}:
            raise ValueError('Primary model not found')
        self.session='live01'
        self.prediction=None
        self._refresh_summary()
        self.notice='Giơ riêng ngón trỏ và giữ yên để bắt đầu viết.'

    def _refresh_summary(self):
        self.live_summary=self.evaluation.summary(self.writer,self.session,
            [m['id'] for m in self.model_descriptions])

    def _complete(self):
        pending=self.recorder.pending
        if pending is None:
            self.prediction=None
            return
        if self.prediction and self.prediction['sample_id']==pending.sample_id:return
        ticket=self.spi_engine.ticket(pending.target_id) if self.spi_engine else None
        prediction=self.recognizer.recognize(pending)
        if self.spi_engine:
            self.spi_engine.submit_prediction(prediction,pending.target_id,ticket)
        prediction['capture_policy']={'version':'0.8','short_gap_ms':self.recorder.bridge_gap*1000,
            'max_bridge_distance_height_units':self.recorder.bridge_distance,
            'tracking_bridges':self.recorder.tracking_bridges}
        row=self.evaluation.record(pending,prediction,self.writer,self.session)
        self.prediction=row['prediction']
        self._refresh_summary()
        self.notice='Đã nhận dạng. Mở tay để viết chữ tiếp; trỏ vào ô nhãn để xác nhận chữ thật.'

    def state(self,include_key=False):
        with self.lock:
            result=super().state(include_key)
            result.update({'app':'airwrite-recognition','version':'0.10.0',
                'primary_model':self.primary_model,'models':self.model_descriptions,
                'prediction':self.prediction,'live_summary':self.live_summary,
                'scope':'single_person_local_test','spi_enabled':False,
                'hands_free':True,'gesture_control':self.controls.status(),
                'tracking_bridges':self.recorder.tracking_bridges,
                'recorder_message':self.recorder.message})
            result['recognition_min_points']=self.config['recorder']['min_points']
            result['spi']=self.spi_engine.status() if self.spi_engine else None
            if self.controls.last is not None:result['notice']=self.controls.hint
            result['gesture_control']['ink_active']=bool(self.controls.ink_active and
                result['point_fresh'] and result['state']=='DRAWING')
            if result['state']=='READY' and self.controls.previous_state in ('DRAWING','PEN_UP'):
                result['gesture_control']['hint']='Nét đã hủy vì tracking gián đoạn hoặc hết thời gian. Giữ yên ngón trỏ để viết lại.'
                result['notice']=result['gesture_control']['hint']
            return result

    def frame(self,payload):
        with self.lock:
            try:super().frame(payload)
            except Exception:
                if self.spi_engine:self.spi_engine.stop('camera_frame_error')
                raise
            self._sync_spi_context()
            self._complete()
            truth=self.controls.consume_feedback()
            if truth and self.prediction:
                self._feedback(self.prediction['sample_id'],truth)
            return self.state()

    def _sync_spi_context(self):
        if not self.spi_engine:return
        obs=self.recorder.latest
        if self.controls.event in ('cancelled','cancelled_review'):
            self.spi_engine.stop('gesture_cancel')
        elif obs is not None:
            self.spi_engine.observe(obs.target_id,obs.captured_at,
                obs.captured_at+self.spi_engine.config['runtime']['max_auth_lease_ms']/1000,
                authorized=obs.authorized,owner_verified=obs.owner_verified,source='local_demo')

    def _feedback(self,sample_id,truth):
        row=self.evaluation.feedback(sample_id,truth,self.writer,self.session)
        self.prediction=row['prediction']
        self._refresh_summary()

    def action(self,payload):
        with self.lock:
            self._owner(payload['client_id'])
            action=payload['action']
            if action in ('start','toggle','pen','finish','next','discard','save','label'):
                raise ValueError('Luồng này điều khiển hoàn toàn bằng bàn tay; không nhận phím hoặc nút viết.')
            if action=='feedback':
                if not self.prediction or payload.get('sample_id')!=self.prediction['sample_id']:
                    raise ValueError('Lần thử đã thay đổi. Chỉ gán nhãn cho kết quả đang xem.')
                self._feedback(payload['sample_id'],payload['truth'])
                self.notice='Đã xác nhận nhãn thật. Mở tay để viết chữ tiếp.'
            else:
                if action=='profile':
                    if payload.get('mode','gesture')!='gesture':raise ValueError('Chỉ hỗ trợ điều khiển bằng bàn tay.')
                    payload={**payload,'mode':'gesture'}
                super().action(payload)
                if self.spi_engine and action in ('profile','release'):
                    self.spi_engine.stop('profile_changed' if action=='profile' else 'camera_released')
                self._complete()
                if action=='profile':
                    self._refresh_summary()
                    self.notice='Đã đổi phiên thử. Mở bàn tay để chuẩn bị.'
                elif action=='release':
                    self.controls.reset()
                    self.notice='Camera đã tắt. Kết quả đang xem được giữ lại.'
            return self.state()

    def export_zip(self):
        with self.lock:return self.evaluation.export_zip(self.writer,self.session)

    def close(self):
        try:
            if self.spi_engine:self.spi_engine.close()
        finally:super().close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='config/recognition.json')
    parser.add_argument('--port',type=int)
    args=parser.parse_args()
    settings=json.loads(Path(args.config).read_text(encoding='utf-8'))
    config=load_collection_config(settings['capture_config'])
    recognizer=DrawingRecognizer(settings['models'],settings['device'],settings['threads'])
    spi_settings=settings.get('spi',{})
    if spi_settings.get('mode','dry_run')!='dry_run':parser.error('Local webcam supports only SPI dry-run')
    spi=None
    if spi_settings.get('enabled',False):
        spi=SpiEngine(load_config(spi_settings['config']),DryTransport(verbose=False,history_limit=256),
            Path(spi_settings['journal_directory'])/'dry_run.sqlite3',settings['primary_model'])
    engine=RecognitionWeb(config,recognizer,settings['evaluation_directory'],settings['primary_model'],
                          handsfree_config=settings.get('handsfree'),spi_engine=spi,
                          min_points=settings.get('recognition_min_points'))
    server=None
    try:
        engine.detector=HandDetector(config['hand_model'])
        server=make_server(engine,args.port if args.port is not None else settings['port'],ASSETS)
        print(f'AirWrite recognition ready: http://127.0.0.1:{server.server_port}',flush=True)
        print('SPI dry-run preview; no physical output; finalized training data unchanged.',flush=True)
        server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt:pass
    finally:
        if server:server.server_close()
        engine.close()


if __name__=='__main__':main()
