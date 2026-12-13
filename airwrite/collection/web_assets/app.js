'use strict';
const $=id=>document.getElementById(id);
const video=$('video'),overlay=$('overlay'),glyph=$('glyphCanvas');
const ctx=glyph.getContext('2d'),octx=overlay.getContext('2d');
const capture=document.createElement('canvas'),captureContext=capture.getContext('2d');
const clientId=crypto.randomUUID();
let apiKey='',state=null,stream=null,alive=false,busy=false,frameBusy=false,toastTimer;
let frameCount=0,fpsAt=performance.now(),lastPreviewId=null;
function toast(message){$('toast').textContent=message;$('toast').hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').hidden=true,6500);}
async function api(path,body){
  const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-Airwrite-Key':apiKey},body:JSON.stringify({...body,client_id:clientId})});
  const data=await response.json();
  if(!response.ok)throw new Error(data.error||'Không kết nối được với máy chủ thu dữ liệu.');
  return data;
}
function renderGlyph(strokes){
  ctx.fillStyle='#000';ctx.fillRect(0,0,224,224);
  const points=strokes.flat();
  if(!points.length)return;
  const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
  const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
  const scale=176/Math.max(x1-x0,y1-y0,1e-6),cx=(x0+x1)/2,cy=(y0+y1)/2;
  ctx.strokeStyle='#fff';ctx.fillStyle='#fff';ctx.lineWidth=7;ctx.lineCap='round';ctx.lineJoin='round';
  for(const stroke of strokes){if(!stroke.length)continue;ctx.beginPath();stroke.forEach((p,i)=>{const x=(p[0]-cx)*scale+112,y=(p[1]-cy)*scale+112;i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();for(const p of stroke){ctx.beginPath();ctx.arc((p[0]-cx)*scale+112,(p[1]-cy)*scale+112,3.5,0,Math.PI*2);ctx.fill();}}
}
function drawOverlay(){
  if(!state)return;
  const [w,h]=state.frame_size;overlay.width=w;overlay.height=h;
  octx.clearRect(0,0,w,h);octx.strokeStyle='#7bffc0';octx.lineWidth=3;octx.lineJoin='round';octx.lineCap='round';
  for(const stroke of state.strokes){if(stroke.length<2)continue;octx.beginPath();stroke.forEach((p,i)=>i?octx.lineTo(p[0]*h,p[1]*h):octx.moveTo(p[0]*h,p[1]*h));octx.stroke();}
  if(state.point&&alive&&state.state!=='REVIEW'){octx.beginPath();octx.fillStyle='#c6ff75';octx.arc(state.point[0]*h,state.point[1]*h,8,0,2*Math.PI);octx.fill();octx.strokeStyle='#fff';octx.lineWidth=2;octx.stroke();}
}
function update(data,profile=false){
  state=data;
  const active=['DRAWING','PEN_UP'].includes(state.state),review=state.state==='REVIEW';
  if(profile){$('writer').value=state.writer;$('session').value=state.session;$('mode').value=state.mode;$('mirror').checked=state.mirror;}
  const names={READY:'Sẵn sàng',DRAWING:'Đang viết',PEN_UP:'Đã nhấc bút',REVIEW:'Xem lại mẫu'};
  $('stateBadge').textContent=names[state.state];$('stateBadge').className='state-badge'+(active?' recording':review?' review':'');
  $('handStatus').textContent=alive?state.hand_message:'Chưa bật camera';$('notice').textContent=state.notice;
  $('applyProfile').disabled=active||review||busy;
  for(const id of ['writer','session','mode','mirror'])$(id).disabled=active||review||busy;
  document.querySelectorAll('[data-label]').forEach(button=>{const selected=button.dataset.label===state.label;button.classList.toggle('selected',selected);button.setAttribute('aria-pressed',String(selected));button.disabled=active||review||busy;});
  $('labelHint').textContent=state.label==='UNKNOWN'?'Viết chữ ngoài S/G/R/T hoặc một nét lỗi có chủ đích.':`Viết đúng chữ ${state.label}. Chỉ đổi nhãn khi chưa bắt đầu mẫu mới.`;
  $('startButton').disabled=busy||!alive||review||state.mode!=='manual';
  $('startButton').replaceChildren(document.createTextNode(state.state==='DRAWING'?'Nhấc bút ':state.state==='PEN_UP'?'Vẽ tiếp ':'Bắt đầu viết '));
  const key=document.createElement('kbd');key.textContent='Space';$('startButton').append(key);
  $('finishButton').disabled=busy||!active||!alive;$('discardButton').disabled=busy||state.state==='READY';
  $('saveButton').disabled=busy||!review||!state.quality_ok;
  $('controlHint').textContent=state.mode==='manual'?'Space: bắt đầu, nhấc bút hoặc vẽ tiếp. Enter: kết thúc chữ. Y: lưu mẫu đang xem.':'Mở tay để chuẩn bị; giơ trỏ để vẽ; chụm cái–trỏ để nhấc bút; nắm tay để kết thúc. Y để lưu.';
  $('qualityBadge').textContent=review?(state.quality_ok?'Đạt kiểm tra':'Cần viết lại'):(active?'Đang ghi nét':'Chờ nét vẽ');
  $('qualityBadge').className='quality-badge'+(review?(state.quality_ok?' pass':' fail'):'');
  $('qualityDetail').textContent=review?(state.quality_ok?`${state.quality.point_count} điểm · ${state.quality.stroke_count} nét · ${(state.quality.duration_ms/1000).toFixed(1)} giây`:state.quality_reasons.join('. ')):'Ảnh 224 × 224, nét trắng, nền đen.';
  $('glyphPlaceholder').hidden=state.strokes.flat().length>0;
  $('reviewImage').hidden=!review;$('glyphCanvas').hidden=review;
  if(review&&lastPreviewId!==state.sample_id){$('reviewImage').src=state.preview_png;lastPreviewId=state.sample_id;}
  if(!review){lastPreviewId=null;renderGlyph(state.strokes);}
  $('counts').replaceChildren(...state.classes.map(label=>{const item=document.createElement('div');item.className='count-item'+(label===state.label?' active':'');const name=document.createElement('small');name.textContent=label;const count=document.createElement('strong');count.textContent=state.counts[label];item.append(name,count);return item;}));
  $('publicCount').textContent=Object.values(state.public_counts).reduce((a,b)=>a+b,0).toLocaleString('vi-VN');
  video.classList.toggle('mirrored',state.mirror);drawOverlay();
}
async function action(name,extra={}){
  if(busy)return;
  busy=true;if(state)update(state);
  try{while(frameBusy)await new Promise(resolve=>setTimeout(resolve,10));const data=await api('/api/action',{action:name,...extra});update(data);if(name==='save')toast(data.notice);}
  catch(error){toast(error.message);}
  finally{busy=false;if(state)update(state);}
}
async function sendFrames(){
  if(!alive)return;
  const started=performance.now();
  if(video.readyState>=2&&!frameBusy&&!busy&&state?.state!=='REVIEW'){
    frameBusy=true;
    try{
      capture.width=Math.min(640,video.videoWidth);capture.height=Math.round(capture.width*video.videoHeight/video.videoWidth);
      const captured_ms=Date.now();captureContext.save();
      if(state?.mirror){captureContext.translate(capture.width,0);captureContext.scale(-1,1);}
      captureContext.drawImage(video,0,0,capture.width,capture.height);captureContext.restore();
      const image=capture.toDataURL('image/jpeg',.8).split(',')[1];
      update(await api('/api/frame',{image,captured_ms}));
      frameCount++;if(performance.now()-fpsAt>1500){$('fps').textContent=`Camera · ${Math.round(frameCount*1000/(performance.now()-fpsAt))} FPS`;frameCount=0;fpsAt=performance.now();}
    }catch(error){$('handStatus').textContent=error.message;}
    finally{frameBusy=false;}
  }
  if(alive)setTimeout(sendFrames,Math.max(10,67-(performance.now()-started)));
}
async function enableCamera(){
  if(alive)return stopCamera();
  $('enableCameraLarge').disabled=true;$('cameraButton').disabled=true;
  try{
    if(!navigator.mediaDevices?.getUserMedia)throw new Error('Trình duyệt này chưa hỗ trợ camera. Hãy mở địa chỉ localhost bằng Chrome hoặc Edge.');
    const device=$('cameraDevice').value;
    stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480},...(device?{deviceId:{exact:device}}:{})},audio:false});
    video.srcObject=stream;await video.play();alive=true;
    $('cameraEmpty').hidden=true;$('cameraPill').hidden=false;$('cameraButton').textContent='Tắt camera';
    const devices=await navigator.mediaDevices.enumerateDevices();
    const selectedDevice=stream.getVideoTracks()[0]?.getSettings().deviceId;
    $('cameraDevice').replaceChildren(...devices.filter(d=>d.kind==='videoinput').map((d,i)=>{const option=document.createElement('option');option.value=d.deviceId;option.textContent=d.label||`Camera ${i+1}`;option.selected=d.deviceId===selectedDevice;return option;}));
    if(state)update(state);sendFrames();
  }catch(error){const message={NotAllowedError:'Camera chưa được cho phép. Chọn Cho phép camera trong trình duyệt rồi thử lại.',NotFoundError:'Không tìm thấy camera trên máy.',NotReadableError:'Camera đang bị ứng dụng khác sử dụng. Hãy đóng ứng dụng đó rồi thử lại.'}[error.name]||error.message;toast(message);}
  finally{$('enableCameraLarge').disabled=false;$('cameraButton').disabled=false;}
}
async function stopCamera(){
  alive=false;stream?.getTracks().forEach(track=>track.stop());stream=null;video.srcObject=null;
  $('cameraEmpty').hidden=false;$('cameraPill').hidden=true;$('cameraButton').textContent='Bật camera';
  await action('release');if(state)update(state);
}
$('enableCameraLarge').addEventListener('click',enableCamera);$('cameraButton').addEventListener('click',enableCamera);
$('cameraDevice').addEventListener('change',async()=>{if(alive){await stopCamera();await enableCamera();}});
$('applyProfile').addEventListener('click',()=>action('profile',{writer:$('writer').value.trim(),session:$('session').value.trim(),mode:$('mode').value,mirror:$('mirror').checked}));
document.querySelectorAll('[data-label]').forEach(button=>button.addEventListener('click',()=>action('label',{label:button.dataset.label})));
$('startButton').addEventListener('click',()=>action(state?.state==='READY'?'start':'pen'));
$('finishButton').addEventListener('click',()=>action('finish'));
$('discardButton').addEventListener('click',()=>action('discard'));
$('saveButton').addEventListener('click',()=>action('save',{sample_id:state?.sample_id}));
document.addEventListener('keydown',event=>{
  if(event.repeat||event.ctrlKey||event.altKey||event.metaKey||['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName))return;
  const key=event.key.toLowerCase();
  if(key===' '){event.preventDefault();if(!$('startButton').disabled)$('startButton').click();}
  else if(key==='enter'&&!$('finishButton').disabled){event.preventDefault();$('finishButton').click();}
  else if(key==='y'&&!$('saveButton').disabled)$('saveButton').click();
  else if(['r','c'].includes(key)&&!$('discardButton').disabled)$('discardButton').click();
  else if('12345'.includes(key)&&key.length===1){const button=document.querySelectorAll('[data-label]')[Number(key)-1];if(!button.disabled)button.click();}
});
window.addEventListener('beforeunload',()=>{stream?.getTracks().forEach(t=>t.stop());if(apiKey)fetch('/api/action',{method:'POST',keepalive:true,headers:{'Content-Type':'application/json','X-Airwrite-Key':apiKey},body:JSON.stringify({action:'release',client_id:clientId})}).catch(()=>{});});
(async()=>{try{const response=await fetch('/api/status');const data=await response.json();apiKey=data.api_key;update(data,true);setInterval(async()=>{if(frameBusy||busy)return;try{const r=await fetch('/api/status');update(await r.json());}catch{$('handStatus').textContent='Mất kết nối với máy chủ. Hãy mở lại web thu dữ liệu.';}},800);}catch{toast('Máy chủ chưa sẵn sàng. Hãy tải lại trang sau vài giây.');}})();
