"""Local web adapter for Engine 1. Camera frames stay on this computer.

No hosted services, CDN assets, microphone, model training or SPI writes.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import mimetypes
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path

from PIL import Image

from ..data import CLASSES
from ..images import render
from ..vision import HandDetector,gesture
from .cli import load_collection_config,pick_single_right
from .controls import GestureControls
from .core import DrawingRecorder,Observation
from .storage import DatasetStore,identifier

ASSETS=Path(__file__).with_name('web_assets')
MAX_BODY=1_200_000
QUALITY_VI={'too_few_points':'Chưa đủ điểm nét vẽ','too_short':'Thời gian viết quá ngắn',
            'too_small':'Chữ quá nhỏ','too_little_motion':'Ngón tay chưa di chuyển đủ'}


class CollectorWeb:
    def __init__(self,config,data,public_report=None,detector=None):
        self.config=config
        self.store=DatasetStore(data)
        self.recorder=DrawingRecorder(config['recorder'],config['camera']['max_frame_age_ms'])
        self.controls=GestureControls(config['gestures'])
        self.detector=detector
        self.lock=threading.RLock()
        self.key=secrets.token_urlsafe(32)
        self.writer='member01'
        self.session='day01'
        self.label='S'
        self.mode='manual'
        self.mirror=True
        self.frame_id=0
        self.camera_owner=None
        self.last_frame_at=-1e30
        self.hand_message='Chưa bật camera'
        self.hand_info={}
        self.notice='Bật camera, đưa tay phải vào khung rồi bắt đầu.'
        self.counts=self.store.counts(self.writer,self.session)
        self.last_saved=None
        self.preview_id=None
        self.preview_png=None
        self.public_counts={c:0 for c in CLASSES}
        if public_report and Path(public_report).is_file():
            self.public_counts=json.loads(Path(public_report).read_text(encoding='utf-8'))['class_counts']
        model=Path(config['hand_model'])
        self.model_hash=hashlib.sha256(model.read_bytes()).hexdigest() if model.is_file() else 'test-detector'

    def _owner(self,client,claim=False):
        identifier(client,'client')
        if self.camera_owner and self.camera_owner!=client and time.monotonic()-self.last_frame_at<5:
            raise ValueError('Camera đang được dùng ở tab khác. Hãy tắt camera ở tab đó trước.')
        if claim:
            self.camera_owner=client

    def state(self,include_key=False):
        with self.lock:
            now=time.monotonic()
            self.recorder.tick(now)
            pending=self.recorder.pending
            if pending is not None and pending.sample_id!=self.preview_id:
                stream=io.BytesIO()
                render(pending.strokes).save(stream,format='PNG')
                self.preview_png='data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()
                self.preview_id=pending.sample_id
            if pending is None:
                self.preview_id=self.preview_png=None
            fresh=self.recorder.latest is not None and self.recorder._usable(self.recorder.latest,now)
            point=self.recorder.latest.point if fresh else None
            result={'app':'airwrite-collector','version':'0.3.0',
                    'state':self.recorder.state,'writer':self.writer,'session':self.session,
                    'label':self.label,'mode':self.mode,'mirror':self.mirror,'classes':CLASSES,
                    'counts':self.counts,'public_counts':self.public_counts,
                    'hand_message':self.hand_message,'notice':self.notice,
                    'strokes':self.recorder.strokes,'point':point,
                    'point_fresh':fresh,'tracking':self.hand_info,
                    'frame_size':self.recorder.frame_size or (self.recorder.latest.frame_size if self.recorder.latest else (640,480)),
                    'sample_id':pending.sample_id if pending else None,
                    'quality':pending.quality if pending else None,
                    'quality_ok':pending.quality_ok if pending else None,
                    'quality_reasons':[QUALITY_VI.get(r,r) for r in pending.quality_reasons] if pending else [],
                    'preview_png':self.preview_png,'last_saved':self.last_saved}
            if include_key: result['api_key']=self.key
            return result

    def frame(self,payload):
        import cv2
        import numpy as np
        client=payload['client_id']
        received=time.monotonic()
        captured_ms=payload.get('captured_ms')
        if not isinstance(captured_ms,(int,float)) or not math.isfinite(captured_ms):
            raise ValueError('Thiếu thời gian của frame camera.')
        age=time.time()-captured_ms/1000
        if age<-.5 or age>5: raise ValueError('Frame camera đã cũ. Hãy tắt rồi bật camera lại.')
        image_bytes=base64.b64decode(payload['image'],validate=True)
        with Image.open(io.BytesIO(image_bytes)) as header:
            width,height=header.size
            if header.format!='JPEG' or not 100<=width<=1280 or not 100<=height<=960:
                raise ValueError('Kích thước hoặc định dạng camera không hợp lệ.')
        frame=cv2.imdecode(np.frombuffer(image_bytes,dtype=np.uint8),cv2.IMREAD_COLOR)
        if frame is None: raise ValueError('Không đọc được ảnh camera.')
        with self.lock:
            self._owner(client,claim=True)
            self.recorder.tick(received)
            self.last_frame_at=received
            if self.recorder.state=='REVIEW' and not getattr(self,'process_review_frames',False): return self.state()
            if self.detector is None:
                self.detector=HandDetector(self.config['hand_model'])
            hands=self.detector.detect(frame,self.config['roi'],received)
            selected,message=pick_single_right(hands,self.mirror,self.config['min_handedness_score'])
            self.hand_message={'Right hand found':'Đã thấy tay phải',
                'No confident right hand':'Đưa tay phải rõ hơn vào khung',
                'Multiple right hands: keep one writer in view':'Có nhiều tay phải. Chỉ để một người viết trong khung.'}[message]
            point=None if selected is None else (float(selected.points[8,0]*width/height),float(selected.points[8,1]))
            g='MISSING' if selected is None else gesture(selected,width/height)
            self.frame_id+=1
            now=time.monotonic()
            self.hand_info={'pose_source':'world_3d' if selected is not None and selected.world_points is not None else 'image_2d',
                'handedness_score':float(selected.score) if selected is not None else None,
                'frame_processing_ms':(now-received)*1000,
                'frame_gap_ms':(now-self.recorder.latest.now)*1000 if self.recorder.latest is not None else None}
            previous=self.recorder.state
            obs=Observation(self.frame_id,received-max(age,0),now,(width,height),
                            f'collection-{self.writer}',point,owner_verified=selected is not None,gesture=g,
                            missing_reason='ambiguous_hands' if message.startswith('Multiple') else 'hand_missing')
            if self.mode=='gesture': self.controls.observe(self.recorder,obs)
            else: self.recorder.observe(obs)
            if previous in ('DRAWING','PEN_UP') and self.recorder.state=='READY':
                self.notice='Mẫu đã hủy vì mất tay, đổi khung hoặc quá thời gian. Hãy bắt đầu lại.'
            if self.recorder.state=='REVIEW': self.notice='Xem lại chữ bên phải rồi chọn Lưu mẫu hoặc Bỏ mẫu.'
            return self.state()

    def action(self,payload):
        with self.lock:
            self._owner(payload['client_id'])
            action=payload['action']
            r=self.recorder
            now=time.monotonic()
            if action=='profile':
                if r.state!='READY': raise ValueError('Hãy lưu hoặc bỏ mẫu trước khi đổi người, buổi hoặc chế độ.')
                writer=identifier(payload.get('writer',self.writer),'Người viết')
                session=identifier(payload.get('session',self.session),'Buổi thu')
                mode=payload.get('mode',self.mode)
                if mode not in ('manual','gesture'): raise ValueError('Chế độ không hợp lệ.')
                mirror=payload.get('mirror',self.mirror)
                if not isinstance(mirror,bool): raise ValueError('Tùy chọn gương không hợp lệ.')
                self.writer,self.session,self.mode,self.mirror=writer,session,mode,mirror
                r.cancel()
                r.latest=None
                self.controls.reset()
                self.counts=self.store.counts(writer,session)
                self.notice='Đã áp dụng phiên thu. Đưa tay phải vào khung.'
            elif action=='label':
                if r.state!='READY': raise ValueError('Hãy lưu hoặc bỏ mẫu trước khi đổi chữ.')
                if payload['label'] not in CLASSES: raise ValueError('Nhãn không hợp lệ.')
                self.label=payload['label']
                self.notice=f'Đang thu lớp {self.label}.'
            elif action in ('start','toggle'):
                if self.mode!='manual': raise ValueError('Đang ở chế độ cử chỉ. Dùng tay hoặc đổi lại chế độ phím.')
                if r.state!='READY': raise ValueError('Đã có mẫu đang viết hoặc đang xem lại.')
                if not r.start(now):
                    raise ValueError('Chưa thấy tay phải đủ rõ. Bật camera và đưa đầu ngón trỏ vào khung.')
                self.notice='Đang ghi nét. Nhấc bút khi cần chuyển sang nét khác.'
            elif action=='pen':
                if r.state=='DRAWING': r.pen_up()
                elif r.state=='PEN_UP': r.pen_down()
                else: raise ValueError('Chưa có chữ đang viết.')
                self.notice='Đã nhấc bút, di chuyển đến đầu nét tiếp theo.' if r.state=='PEN_UP' else 'Đang vẽ tiếp nét mới.'
            elif action=='finish':
                if r.finish(now) is None: raise ValueError('Chưa thể kết thúc. Cần thấy tay phải và có nét đang viết.')
                self.notice='Xem lại chữ. Chỉ lưu khi đúng nhãn và không có nét thừa.'
            elif action=='save':
                requested=payload.get('sample_id')
                if self.last_saved and requested==self.last_saved['id']:
                    return self.state()
                if r.pending is None or requested!=r.pending.sample_id: raise ValueError('Mẫu xem lại đã thay đổi.')
                if not r.pending.quality_ok: raise ValueError('Mẫu chưa đạt kiểm tra chất lượng. Hãy bỏ và viết lại.')
                provenance={'engine':'collection-web-v0.3','selection':'single_right_hand_collection',
                    'mode':self.mode,'mirror_input':self.mirror,'roi':self.config['roi'],
                    'synthetic':False,'hand_model_sha256':self.model_hash,
                    'config_sha256':hashlib.sha256(json.dumps(self.config,sort_keys=True).encode()).hexdigest()}
                sample_id=r.pending.sample_id
                self.store.save(r.pending,self.label,self.writer,self.session,provenance)
                r.accepted()
                self.counts=self.store.counts(self.writer,self.session)
                self.last_saved={'id':sample_id,'label':self.label,'count':self.counts[self.label]}
                self.notice=f'Đã lưu mẫu {self.label}. Phiên này có {self.counts[self.label]} mẫu lớp này.'
            elif action in ('discard','release'):
                if action=='discard' or r.state!='REVIEW':
                    r.cancel()
                    self.controls.reset()
                if action=='release':
                    self.camera_owner=None
                    self.hand_message='Camera đã tắt'
                self.notice='Đã bỏ mẫu. Sẵn sàng viết lại.' if action=='discard' else 'Camera đã tắt. Mẫu đang xem vẫn có thể lưu.'
            else: raise ValueError('Thao tác không hợp lệ.')
            return self.state()

    def close(self):
        if self.detector is not None: self.detector.close()


def make_server(engine,port,assets_directory=None):
    static_root=Path(assets_directory) if assets_directory is not None else ASSETS
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass

        def reply(self,code,body,content_type='application/json; charset=utf-8',headers=None):
            if isinstance(body,dict): body=json.dumps(body,ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            for name,value in (headers or {}).items():self.send_header(name,value)
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Permissions-Policy','camera=(self), microphone=()')
            self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            try: self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError): pass

        def allowed(self):
            allowed={f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}
            return self.headers.get('Host') in allowed

        def do_GET(self):
            if not self.allowed(): return self.reply(403,{'error':'Chỉ truy cập từ localhost.'})
            if self.path=='/api/status': return self.reply(200,engine.state(include_key=True))
            if self.path=='/api/export' and hasattr(engine,'export_zip'):
                if not secrets.compare_digest(self.headers.get('X-Airwrite-Key',''),engine.key):
                    return self.reply(403,{'error':'Hãy tải lại trang trước khi xuất dữ liệu.'})
                try:
                    content=engine.export_zip()
                    return self.reply(200,content,'application/zip',
                        {'Content-Disposition':'attachment; filename="airwrite-live-eval.zip"'})
                except (ValueError,OSError) as error:return self.reply(400,{'error':str(error)})
            assets={'/':'index.html','/app.js':'app.js','/style.css':'style.css'}
            name=assets.get(self.path.split('?')[0])
            if not name: return self.reply(404,{'error':'Không tìm thấy.'})
            path=static_root/name
            self.reply(200,path.read_bytes(),mimetypes.guess_type(name)[0]+'; charset=utf-8')

        def do_POST(self):
            origin=self.headers.get('Origin')
            if (not self.allowed() or (origin and origin not in
                    {f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'})):
                return self.reply(403,{'error':'Nguồn truy cập không hợp lệ.'})
            if not secrets.compare_digest(self.headers.get('X-Airwrite-Key',''),engine.key):
                return self.reply(403,{'error':'Phiên web đã thay đổi. Hãy tải lại trang.'})
            if self.headers.get('Content-Type','').split(';')[0]!='application/json':
                return self.reply(415,{'error':'Cần nội dung JSON.'})
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=MAX_BODY: return self.reply(413,{'error':'Frame quá lớn.'})
                payload=json.loads(self.rfile.read(size))
                if self.path=='/api/frame': result=engine.frame(payload)
                elif self.path=='/api/action': result=engine.action(payload)
                else: return self.reply(404,{'error':'Không tìm thấy.'})
                self.reply(200,result)
            except (ValueError,KeyError,TypeError,OSError) as error:
                self.reply(400,{'error':str(error)})
            except Exception:
                self.reply(500,{'error':'Không xử lý được frame. Hãy tắt rồi bật lại camera.'})
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',default='config/collection.json')
    p.add_argument('--data',default='data/raw')
    p.add_argument('--port',type=int,default=8765)
    args=p.parse_args()
    config=load_collection_config(args.config)
    engine=CollectorWeb(config,args.data,'data/public/kaggle_az/dataset_report.json')
    # Load before publishing readiness so the first frame does not pay model initialization.
    engine.detector=HandDetector(config['hand_model'])
    server=make_server(engine,args.port)
    print(f'Local: http://127.0.0.1:{server.server_port}',flush=True)
    try: server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt: pass
    finally:
        server.server_close()
        engine.close()


if __name__=='__main__': main()
