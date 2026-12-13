'use strict';
const $=id=>document.getElementById(id);
const video=$('video'),overlay=$('overlay'),glyph=$('glyphCanvas');
const ctx=glyph.getContext('2d'),octx=overlay.getContext('2d');
const capture=document.createElement('canvas'),captureContext=capture.getContext('2d');
const clientId=crypto.randomUUID();
let apiKey='',state=null,stream=null,alive=false,busy=false,frameBusy=false,toastTimer;
let frameCount=0,fpsAt=performance.now(),lastPreviewId=null,lastResult='',lastSummary='';
let cameraGeneration=0;
const percent=value=>value===null||value===undefined?'—':`${(value*100).toFixed(1)}%`;
const scorePercent=(value,threshold)=>`${(value*100).toFixed(Math.abs(value-threshold)<.002?3:1)}%`;
function el(tag,text,className){const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(className)node.className=className;return node;}
function toast(message){$('toast').textContent=message;$('toast').hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').hidden=true,6500);}
async function api(path,body){
  const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-Airwrite-Key':apiKey},body:JSON.stringify({...body,client_id:clientId})});
  const data=await response.json();if(!response.ok)throw new Error(data.error||'Không kết nối được với máy chủ nhận dạng.');return data;
}
function renderGlyph(strokes){
  ctx.fillStyle='#000';ctx.fillRect(0,0,224,224);const points=strokes.flat();if(!points.length)return;
  const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
  const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
  const scale=176/Math.max(x1-x0,y1-y0,1e-6),cx=(x0+x1)/2,cy=(y0+y1)/2;
  ctx.strokeStyle='#fff';ctx.fillStyle='#fff';ctx.lineWidth=7;ctx.lineCap='round';ctx.lineJoin='round';
  for(const stroke of strokes){if(!stroke.length)continue;ctx.beginPath();stroke.forEach((p,i)=>{const x=(p[0]-cx)*scale+112,y=(p[1]-cy)*scale+112;i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();for(const p of stroke){ctx.beginPath();ctx.arc((p[0]-cx)*scale+112,(p[1]-cy)*scale+112,3.5,0,Math.PI*2);ctx.fill();}}
}
function drawOverlay(){
  if(!state)return;const [w,h]=state.frame_size;overlay.width=w;overlay.height=h;
  octx.clearRect(0,0,w,h);octx.strokeStyle='#7bffc0';octx.lineWidth=3;octx.lineJoin='round';octx.lineCap='round';
  for(const stroke of state.strokes){if(stroke.length<2)continue;octx.beginPath();stroke.forEach((p,i)=>i?octx.lineTo(p[0]*h,p[1]*h):octx.moveTo(p[0]*h,p[1]*h));octx.stroke();}
  if(state.state==='REVIEW'){
    const control=state.gesture_control,zone=control?.feedback_zone;
    if(zone){const cell=w/zone.labels.length,y=zone.y0*h,height=(zone.y1-zone.y0)*h;
      for(let i=0;i<zone.labels.length;i++){const label=zone.labels[i],hover=control.hover_label===label,selected=state.prediction?.ground_truth===label;
        octx.fillStyle=hover?'rgba(6,124,104,.88)':selected?'rgba(18,92,80,.88)':'rgba(15,35,46,.85)';octx.fillRect(i*cell+2,y,cell-4,height);
        octx.fillStyle='#fff';octx.font=`600 ${Math.max(13,Math.round(h*.034))}px Segoe UI`;octx.textAlign='center';octx.fillText(label==='UNKNOWN'?'KHÁC':label,(i+.5)*cell,y+height*.6);
        if(hover){octx.fillStyle='#a8ffd7';octx.fillRect(i*cell+2,y+height-5,(cell-4)*control.progress,5);}
      }
    }
  }
  if(state.point&&alive&&(state.state!=='REVIEW'||state.gesture_control?.gesture==='DRAW')){
    const control=state.gesture_control||{},x=state.point[0]*h,y=state.point[1]*h;
    octx.beginPath();octx.fillStyle=control.ink_active?'#66ffad':state.state==='PEN_UP'?'#b5cee8':'#ffd36c';octx.arc(x,y,8,0,2*Math.PI);octx.fill();octx.strokeStyle='#fff';octx.lineWidth=2;octx.stroke();
    if(state.state==='READY'&&control.gesture==='DRAW'){octx.beginPath();octx.strokeStyle='#ffd36c';octx.lineWidth=3;octx.arc(x,y,14,-Math.PI/2,-Math.PI/2+Math.PI*2*(control.progress||0));octx.stroke();}
  }
}
function renderResults(){
  const signature=JSON.stringify([state.models,state.prediction]);if(signature===lastResult)return;lastResult=signature;
  const reasons={unknown_class:'Ngoài 4 chữ điều khiển',low_score:'Điểm chưa đạt ngưỡng',close_scores:'Hai lớp quá sát nhau',quality_rejected:'Nét chưa đủ chất lượng',novelty_rejected:'Nét nằm ngoài vùng chữ đã học'};
  $('modelResults').replaceChildren(...state.models.map(model=>{
    const card=el('div',undefined,'model-card'+(model.id===state.primary_model?' primary-model':''));
    const title=el('div',undefined,'model-title');title.append(el('span',model.name),el('small',model.id===state.primary_model?'BẢN CHÍNH':'ĐỐI CHIẾU'));card.append(title);
    const result=state.prediction?.models[model.id];
    if(!result){card.append(el('div','Chờ bạn hoàn thành một chữ mới','model-empty'));return card;}
    const finalLabel=result.decision_label||(result.accepted?result.label:'UNKNOWN');
    const decision=el('div',undefined,'decision');decision.append(el('b',finalLabel||'—',finalLabel==='UNKNOWN'?'unknown':''),el('span',result.accepted?'Chấp nhận':`Từ chối · ${reasons[result.rejection_reason]||'Không đạt điều kiện'}`,result.accepted?'':'rejected'));card.append(decision);
    card.append(el('p',result.score===null?'Không chạy model trên nét không đủ dữ liệu.':`Top-1 gốc ${result.label}: ${scorePercent(result.score,result.threshold)} · ngưỡng ${percent(result.threshold)} · ${(result.latency_ms).toFixed(0)} ms`,'model-detail'));
    if(result.score!==null){const bars=el('div',undefined,'probabilities');for(const label of state.classes){const p=result.probabilities[label]||0;const item=el('div',undefined,'probability'),bar=el('div'),fill=el('i');fill.style.width=`${p*100}%`;bar.append(fill);item.append(el('span',label==='UNKNOWN'?'UNK':label),bar,el('span',percent(p)));bars.append(item);}card.append(bars);}
    return card;
  }));
}
function renderSummary(){
  const summary=state.live_summary,signature=JSON.stringify([state.writer,state.session,summary]);if(signature===lastSummary)return;lastSummary=signature;
  $('trialCount').textContent=`${summary.trials} lần viết mới · ${summary.labelled_trials} lần đã xác nhận nhãn · ${state.writer} / ${state.session}`;
  $('metrics').replaceChildren(...state.models.map(model=>{const m=summary.by_model[model.id],card=el('div',undefined,'metric'),rate=el('div',undefined,'rate');rate.append(document.createTextNode(percent(m.decision_accuracy)),el('small',`${m.decision_correct}/${m.labelled} quyết định đúng`));card.append(el('strong',model.name),rate,el('p',`Top-1 đúng: ${m.raw_correct}/${m.raw_evaluated} (${percent(m.raw_accuracy)})`),el('p',m.unknown_total?`UNKNOWN bị nhận nhầm: ${m.unknown_false_accept}/${m.unknown_total} (${percent(m.unknown_false_accept_rate)})`:'Chưa có lần thử UNKNOWN được gán nhãn.'));return card;}));
  $('metrics').classList.toggle('single-model',state.models.length===1);
  if(!summary.history.length){const row=el('tr'),cell=el('td','Viết một chữ mới để bắt đầu đánh giá.');cell.colSpan=2+state.models.length;row.append(cell);$('history').replaceChildren(row);return;}
  $('history').replaceChildren(...summary.history.map(item=>{const row=el('tr');row.append(el('td',new Date(item.created_at_utc).toLocaleTimeString('vi-VN')),el('td',item.truth||'Chưa xác nhận'));for(const model of state.models){const r=item.models[model.id];row.append(el('td',r?`${r.decision_label||(r.accepted?r.label:'UNKNOWN')} · ${r.accepted?'chấp nhận':'từ chối'}`:'—'));}return row;}));
}
function renderSpi(){
  const spi=state.spi;$('spiPanel').hidden=!spi;
  if(!spi){$('spiFooter').textContent='SPI chưa bật';return;}
  $('spiMode').textContent=spi.fault?'Lỗi · đã khóa phát':'MÔ PHỎNG · không phát phần cứng';
  $('spiContext').textContent=spi.fault?`Lỗi: ${spi.fault}`:spi.context_valid?'Camera và tay đang cập nhật · heartbeat hoạt động':'Đang chờ camera / tay · heartbeat đã ngừng';
  const d=spi.last_decision,actions={forward:'Quay thuận',reverse:'Quay ngược',speed_up:'Tăng tốc',speed_down:'Giảm tốc'};
  const reasons={model_rejected:'Model từ chối',quality_rejected:'Nét chưa đủ chất lượng',context_unavailable:'Camera / tay đã hết hạn',context_changed:'Người hoặc phiên điều khiển đã đổi',primary_model_missing:'Thiếu kết quả model chính',fault_latched:'Bộ phát đang khóa vì lỗi'};
  $('spiDecision').textContent=!d?'Chờ một chữ mới':d.outcome==='simulated'?`${d.label} → ${d.hex_bytes} · ${actions[d.action]}`:d.outcome==='duplicate'?'Mẫu đã xử lý · không gửi lại':d.outcome==='rejected'?`Không phát lệnh · ${reasons[d.reason]||d.reason}`:'Phát lệnh thất bại · xem nhật ký';
  $('spiCounts').textContent=`${spi.counts.command} lệnh · ${spi.counts.stop} STOP · ${spi.counts.heartbeat} heartbeat (${spi.heartbeat_ms} ms khi camera hợp lệ)`;
  $('spiMapping').replaceChildren(...Object.entries(spi.mapping).map(([letter,c])=>el('span',`${letter} → ${c.hex.slice(0,2)} ${c.hex.slice(2)}`)),el('span',`STOP ${spi.control.stop}`),el('span',`HB ${spi.control.heartbeat}`));
  $('spiHistory').replaceChildren(...[...spi.events].reverse().map(event=>{const row=el('tr');row.append(el('td',new Date(event.unix_time*1000).toLocaleTimeString('vi-VN')),el('td',event.ok?event.kind.toUpperCase():'LỖI'),el('td',event.hex_bytes));row.title=event.reason;return row;}));
  $('spiFooter').textContent='SPI mô phỏng · chưa phát ra phần cứng';
}
function update(data,profile=false){
  state=data;const active=['DRAWING','PEN_UP'].includes(state.state),review=state.state==='REVIEW';
  if(profile){$('writer').value=state.writer;$('session').value=state.session;$('mirror').checked=state.mirror;}
  $('profileSummary').textContent=`${state.writer} / ${state.session}`;
  $('historyHeaders').replaceChildren(...['Lần thử gần đây','Nhãn bạn xác nhận',...state.models.map(m=>m.name)].map(title=>el('th',title)));
  const names={READY:'Sẵn sàng',DRAWING:'Đang viết',PEN_UP:'Đã nhấc bút',REVIEW:'Đã nhận dạng'};
  $('stateBadge').textContent=state.state==='READY'&&state.gesture_control?.gesture==='DRAW'?'Giữ yên để bắt đầu':names[state.state];$('stateBadge').className='state-badge'+(active?' recording':review?' review':'');
  $('handStatus').textContent=alive?state.hand_message:'Chưa bật camera';$('notice').textContent=state.notice;
  for(const id of ['writer','session','mirror'])$(id).disabled=active||review||busy;
  const control=state.gesture_control||{},gestureNames={OPEN:'🖐 Bàn tay mở',DRAW:'☝ Ngón trỏ',PEN_UP:'👌 Nhấc bút',FINISH:'✊ Nắm tay',CANCEL:'✌ Dấu V',OTHER:'Đang chuyển động',MISSING:'Chờ bàn tay'};
  $('gestureName').textContent=alive?(gestureNames[control.gesture]||'Chờ bàn tay'):'Camera chưa bật';
  $('gestureHint').textContent=control.hint||'Giữ yên ngón trỏ 0,65 giây để bắt đầu.';
  $('gestureProgress').style.width=`${(control.progress||0)*100}%`;
  $('inkPill').hidden=!alive;$('inkPill').className='ink-pill'+(control.ink_active?' recording':'');
  $('inkPill').textContent=control.ink_active?'● ĐANG GHI NÉT':review?(control.gesture==='CANCEL'?'GIỮ V · BỎ CHỮ':control.gesture==='OPEN'?'MỞ TAY · CHỮ TIẾP':'ĐÃ NHẬN DẠNG'):state.state==='PEN_UP'?'ĐÃ NHẤC BÚT':state.state==='DRAWING'?'GIỮ NÉT · CHỜ TAY':'GIỮ YÊN NGÓN TRỎ';
  $('qualityBadge').textContent=review?(state.quality_ok?'Đủ điểm quỹ đạo':'Thiếu dữ liệu nét'):(active?'Đang ghi nét':'Chờ nét vẽ');
  $('qualityBadge').className=review?(state.quality_ok?'pass':'fail'):'';
  $('qualityDetail').textContent=review?(state.quality_ok?`${state.quality.point_count} điểm · ${state.quality.stroke_count} nét · ${(state.quality.duration_ms/1000).toFixed(1)} giây`:state.quality_reasons.join('. ')):'224 × 224 · nét trắng · nền đen';
  $('glyphPlaceholder').hidden=state.strokes.flat().length>0;$('reviewImage').hidden=!review;$('glyphCanvas').hidden=review;
  if(review&&lastPreviewId!==state.sample_id){$('reviewImage').src=state.preview_png;lastPreviewId=state.sample_id;}if(!review){lastPreviewId=null;renderGlyph(state.strokes);}
  $('feedbackArea').hidden=!state.prediction;for(const item of document.querySelectorAll('[data-truth]')){item.classList.toggle('selected',state.prediction?.ground_truth===item.dataset.truth);item.classList.toggle('hovering',control.hover_label===item.dataset.truth);}
  $('feedbackStatus').textContent=state.prediction?.ground_truth?`Đã xác nhận: ${state.prediction.ground_truth}. Có thể trỏ giữ ô khác để sửa.`:'Có thể bỏ qua; lần chưa gán nhãn không được tính độ chính xác.';
  $('exportButton').setAttribute('aria-disabled',String(busy||!state.live_summary.trials));video.classList.toggle('mirrored',state.mirror);renderResults();renderSummary();renderSpi();drawOverlay();
}
async function action(name,extra={}){
  if(busy)return;busy=true;if(state)update(state);
  try{while(frameBusy)await new Promise(resolve=>setTimeout(resolve,10));update(await api('/api/action',{action:name,...extra}));}
  catch(error){toast(error.message);}finally{busy=false;if(state)update(state);}
}
async function sendFrames(generation){
  if(!alive||generation!==cameraGeneration)return;const started=performance.now();
  if(video.readyState>=2&&!frameBusy&&!busy){
    frameBusy=true;try{
      capture.width=Math.min(640,video.videoWidth);capture.height=Math.round(capture.width*video.videoHeight/video.videoWidth);
      const captured_ms=Date.now();captureContext.save();if(state?.mirror){captureContext.translate(capture.width,0);captureContext.scale(-1,1);}
      captureContext.drawImage(video,0,0,capture.width,capture.height);captureContext.restore();
      update(await api('/api/frame',{image:capture.toDataURL('image/jpeg',.8).split(',')[1],captured_ms}));
      frameCount++;if(performance.now()-fpsAt>1500){$('fps').textContent=`Camera · ${Math.round(frameCount*1000/(performance.now()-fpsAt))} FPS`;frameCount=0;fpsAt=performance.now();}
    }catch(error){$('handStatus').textContent=error.message;}finally{frameBusy=false;}
  }if(alive&&generation===cameraGeneration)setTimeout(()=>sendFrames(generation),Math.max(10,67-(performance.now()-started)));
}
async function enableCamera(){
  if(alive)return stopCamera();$('enableCameraLarge').disabled=true;$('cameraButton').disabled=true;const generation=++cameraGeneration;
  try{
    if(!apiKey)throw new Error('Máy chủ chưa sẵn sàng. Hãy tải lại trang.');
    if(!navigator.mediaDevices?.getUserMedia)throw new Error('Hãy mở địa chỉ localhost bằng Chrome hoặc Edge để dùng camera.');
    const device=$('cameraDevice').value;stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480},...(device?{deviceId:{exact:device}}:{})},audio:false});
    video.srcObject=stream;await video.play();alive=true;frameCount=0;fpsAt=performance.now();$('cameraEmpty').hidden=true;$('cameraPill').hidden=false;$('cameraButton').textContent='Tắt camera';
    const devices=await navigator.mediaDevices.enumerateDevices(),selectedDevice=stream.getVideoTracks()[0]?.getSettings().deviceId;
    $('cameraDevice').replaceChildren(...devices.filter(d=>d.kind==='videoinput').map((d,i)=>{const option=el('option',d.label||`Camera ${i+1}`);option.value=d.deviceId;option.selected=d.deviceId===selectedDevice;return option;}));
    if(state)update(state);sendFrames(generation);
  }catch(error){stream?.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;alive=false;const message={NotAllowedError:'Cho phép camera trong trình duyệt rồi thử lại.',NotFoundError:'Không tìm thấy camera trên máy.',NotReadableError:'Camera đang được ứng dụng khác sử dụng. Hãy tắt camera ở trang thu dữ liệu cũ rồi thử lại.'}[error.name]||error.message;$('cameraHelp').textContent=message;$('enableCameraLarge').hidden=false;toast(message);}
  finally{$('enableCameraLarge').disabled=false;$('cameraButton').disabled=false;}
}
async function stopCamera(){alive=false;cameraGeneration++;stream?.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;$('cameraEmpty').hidden=false;$('cameraHelp').textContent='Camera đã tắt. Mở camera để tiếp tục điều khiển bằng tay.';$('enableCameraLarge').hidden=false;$('cameraPill').hidden=true;$('cameraButton').textContent='Bật camera';await action('release');if(state)update(state);}
$('enableCameraLarge').addEventListener('click',enableCamera);$('cameraButton').addEventListener('click',enableCamera);
$('cameraDevice').addEventListener('change',async()=>{if(alive){await stopCamera();await enableCamera();}});
for(const id of ['writer','session','mirror'])$(id).addEventListener('change',()=>action('profile',{writer:$('writer').value.trim(),session:$('session').value.trim(),mode:'gesture',mirror:$('mirror').checked}));
$('exportButton').addEventListener('click',async event=>{event.preventDefault();if(busy||!state?.live_summary.trials)return;busy=true;update(state);try{const response=await fetch('/api/export',{headers:{'X-Airwrite-Key':apiKey}});if(!response.ok)throw new Error((await response.json()).error);const url=URL.createObjectURL(await response.blob()),link=el('a');link.href=url;link.download=`airwrite-live-${state.writer}-${state.session}.zip`;document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);}catch(error){toast(error.message);}finally{busy=false;update(state);}});
window.addEventListener('beforeunload',()=>{stream?.getTracks().forEach(t=>t.stop());if(apiKey)fetch('/api/action',{method:'POST',keepalive:true,headers:{'Content-Type':'application/json','X-Airwrite-Key':apiKey},body:JSON.stringify({action:'release',client_id:clientId})}).catch(()=>{});});
(async()=>{try{const response=await fetch('/api/status');if(!response.ok)throw new Error('Status unavailable');const data=await response.json();apiKey=data.api_key;update(data,true);setInterval(async()=>{if(frameBusy||busy)return;try{const r=await fetch('/api/status');if(!r.ok)throw new Error('Status unavailable');const next=await r.json();if(next.api_key!==apiKey){apiKey=next.api_key;update(next,true);}else update(next);}catch{$('handStatus').textContent='Mất kết nối với máy chủ. Hãy mở lại Start-Recognition.ps1.';}},800);await enableCamera();}catch{toast('Máy chủ chưa sẵn sàng. Hãy tải lại trang sau vài giây.');}})();
