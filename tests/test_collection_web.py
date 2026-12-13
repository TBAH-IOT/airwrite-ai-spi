import base64
import io
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from PIL import Image

from airwrite.collection.web import CollectorWeb,make_server
from airwrite.collection.core import Observation


class EmptyDetector:
    def detect(self,*args):return []
    def close(self):pass


@pytest.fixture
def web_engine(tmp_path):
    root=Path(__file__).resolve().parents[1]
    config=json.loads((root/'config/collection.json').read_text())
    return CollectorWeb(config,tmp_path/'raw',detector=EmptyDetector())


def test_profile_and_labels_cannot_change_mid_drawing(web_engine):
    engine=web_engine
    t=time.monotonic()
    engine.recorder.observe(Observation(1,t,t,(640,480),'collection-member01',(.3,.3)))
    engine.action({'client_id':'client1','action':'start'})
    assert engine.recorder.state=='DRAWING'
    with pytest.raises(ValueError):engine.action({'client_id':'client1','action':'label','label':'G'})
    with pytest.raises(ValueError):engine.action({'client_id':'client1','action':'profile','writer':'member02'})
    engine.action({'client_id':'client1','action':'pen'})
    assert engine.recorder.state=='PEN_UP'
    engine.action({'client_id':'client1','action':'pen'})
    assert engine.recorder.state=='DRAWING'


def test_save_is_idempotent_and_release_keeps_review(web_engine):
    engine=web_engine
    t=time.monotonic()-.7
    engine.recorder.observe(Observation(1,t,t,(640,480),'collection-member01',(.3,.3)))
    engine.recorder.start()
    for i in range(1,21):
        now=t+i*.03
        engine.recorder.observe(Observation(i+1,now,now,(640,480),'collection-member01',(.3+i*.01,.3)))
    candidate=engine.recorder.finish()
    assert candidate.quality_ok
    engine.action({'client_id':'client1','action':'release'})
    assert engine.recorder.state=='REVIEW'
    command={'client_id':'client1','action':'save','sample_id':candidate.sample_id}
    one=engine.action(command)
    two=engine.action(command)
    assert one['counts']['S']==two['counts']['S']==1
    assert engine.store.counts()['S']==1


def test_frames_require_valid_dimensions_and_do_not_save_without_confirmation(web_engine):
    buffer=io.BytesIO()
    Image.new('RGB',(640,480)).save(buffer,format='JPEG')
    result=web_engine.frame({'client_id':'client1','captured_ms':time.time()*1000,
                            'image':base64.b64encode(buffer.getvalue()).decode()})
    assert result['state']=='READY' and sum(result['counts'].values())==0
    with pytest.raises(ValueError):
        web_engine.frame({'client_id':'client1','captured_ms':time.time()*1000,'image':'not-base64'})


def test_other_active_tab_cannot_change_recording(web_engine):
    web_engine.camera_owner='client1'
    web_engine.last_frame_at=time.monotonic()
    with pytest.raises(ValueError,match='tab'):
        web_engine.action({'client_id':'client2','action':'discard'})


def test_http_assets_and_origin_guard(web_engine):
    server=make_server(web_engine,0)
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    try:
        with urllib.request.urlopen(base) as response:
            html=response.read().decode()
            assert 'Bật camera' in html
            assert response.headers['Permissions-Policy']=='camera=(self), microphone=()'
        with urllib.request.urlopen(base+'/api/status') as response:status=json.load(response)
        assert status['app']=='airwrite-collector'
        payload=json.dumps({'action':'label','label':'G','client_id':'client1'}).encode()
        headers={'Content-Type':'application/json','X-Airwrite-Key':status['api_key'],'Origin':'https://outside.example'}
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(base+'/api/action',data=payload,headers=headers))
        assert e.value.code==403
        headers['Origin']=base
        with urllib.request.urlopen(urllib.request.Request(base+'/api/action',data=payload,headers=headers)) as response:
            assert json.load(response)['label']=='G'
    finally:
        server.shutdown();server.server_close();thread.join(timeout=2)
