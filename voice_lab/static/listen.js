const sampleLink=id=>'/?speaker='+encodeURIComponent(id)
const secs=x=>(x/24000).toFixed(3)
let activeClip=0, audioContext,segmentNode,recordingUrl
function stopSegment(){if(segmentNode){segmentNode.onended=null;segmentNode.stop();segmentNode=null}}
function speakerPage(id){
 const groups=db.groups.filter(r=>r[3]===id)
 if(!groups.length){$('content').textContent='Speaker unavailable.';return}
 const label=voice(id,groups[0])
 document.title=label+' · Voice Lab'
 $('filters').innerHTML=''
 $('title').innerHTML='<div class="bar"><div><a href="/#speakers">‹ Speakers</a><h1>'+esc(label)+'</h1><p>'+esc(uniq(groups,2).join(', '))+' · '+esc(uniq(groups,1).join(', '))+' · '+esc(uniq(groups,4).join(', '))+'</p></div><select id="switchVoice" aria-label="Select speaker"></select></div>'
 const opts=new Map()
 for(const r of db.groups)if(r[3])opts.set(r[3],voice(r[3],r))
 $('switchVoice').innerHTML=[...opts].sort((a,b)=>a[1].localeCompare(b[1])).map(([k,v])=>'<option value="'+esc(k)+'" '+(id===k?'selected':'')+'>'+esc(v)+'</option>').join('')
 $('switchVoice').onchange=e=>location.assign(sampleLink(e.target.value))
 $('content').innerHTML='<section>Checking training approvals and loading sample timings…</section>'
 fetch('/api/speaker/'+encodeURIComponent(id)).then(r=>{if(!r.ok)throw Error();return r.json()}).then(rows=>{
  if(!rows.length){$('content').innerHTML='<section><h2>No approved previews available yet</h2><p>Only saved sample clips that have passed the training checks are shown. The batch may contain other approved recordings.</p><a href="/">Back to Data Explorer</a></section>';return}
  $('content').innerHTML='<div class="audition"><section class="clips"><h2>Approved samples <span class="pill">'+rows.length+'</span></h2><div id="playlist"></div></section><div id="inspect"></div></div>'
  function pick(i){
   if(!$('inspect'))return
   $('playlist').querySelectorAll('button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j))
   inspectClip(rows[i],i,rows.length)
  }
  rows.forEach((r,i)=>{
   const b=document.createElement('button')
   b.innerHTML='<span class="bar"><small>'+String(i+1).padStart(2,'0')+' · '+esc(r.style)+'</small><small>'+secs(r.samples)+' s</small></span><span class="clipText" lang="hi">'+esc(r.text)+'</span>'
   b.onclick=()=>pick(i);$('playlist').append(b)
  })
  pick(0)
 }).catch(()=>{if($('switchVoice'))$('content').innerHTML='<section>Could not load approved samples. Refresh to retry.</section>'})
}
async function inspectClip(row,i,total){
 const token=++activeClip
 stopSegment()
 if($('recording'))$('recording').pause()
 if(recordingUrl){URL.revokeObjectURL(recordingUrl);recordingUrl=null}
 const box=$('inspect'),url='/api/sample/'+row.batch+'/'+String(row.number).padStart(2,'0')
 box.innerHTML='<section><div class="bar"><h2>Sample '+(i+1)+' of '+total+'</h2><span class="pill">'+(row.issue?'Excluded · review':'Training eligible')+'</span></div><p class="hindi" lang="hi">'+esc(row.text)+'</p><audio id="recording" controls preload="auto"></audio><div class="bar"><small>24 kHz mono · '+secs(row.samples)+' s · '+row.words+' words · '+row.phones+' phonemes</small><div class="row"><a download="'+esc(row.id)+'.wav" href="'+url+'.wav">WAV ↓</a><a download="'+esc(row.id)+'.json" href="'+url+'.json">Annotation ↓</a></div></div></section><section id="wave">Loading waveform…</section><section id="timing">Loading MFA timing…</section>'
 try{
  const res=await fetch(url+'.json');if(!res.ok)throw Error()
  const record=await res.json()
  if(token!==activeClip)return
  if(record.id!==row.id||record.samples!==row.samples)throw Error()
  const ids=document.createElement('div')
  ids.className='clipIdentifiers'
  for(const [label,value] of [['Clip ID',record.id],['Speaker ID',record.speaker||row.speaker||new URLSearchParams(location.search).get('speaker')]]){
   if(!value)continue
   const line=document.createElement('div'),caption=document.createElement('small'),code=document.createElement('code'),copy=document.createElement('button')
   caption.textContent=label;code.textContent=value
   copy.textContent='Copy';copy.setAttribute('aria-label','Copy '+label)
   copy.onclick=async()=>{
    try{await navigator.clipboard.writeText(value);copy.textContent='Copied'}
    catch{const range=document.createRange();range.selectNodeContents(code);const selection=getSelection();selection.removeAllRanges();selection.addRange(range);copy.textContent='Selected'}
    setTimeout(()=>{copy.textContent='Copy'},1600)
   }
   line.append(caption,code,copy);ids.appendChild(line)
  }
  $('recording').before(ids)
  const a=record.annotation,audio=$('recording'),words=a.words,phones=a.phones
  const ms=t=>Number((t/24).toFixed(2))+' ms', fixed=(x,unit)=>x==null?'—':Number(x).toFixed(1)+' '+unit
  const chips=words.map((v,k)=>'<button class="word" data-word="'+k+'" title="'+secs(v.start)+' – '+secs(v.end)+' s"><span lang="hi">'+esc(v.text)+'</span><small>'+secs(v.start)+' s</small></button>').join('')
  $('timing').innerHTML='<div class="bar"><h2>Word boundaries</h2><small>Hindi MFA · '+esc(row.style)+'</small></div><p>Select a word to inspect it. Use the play buttons to hear each segment.</p><div id="wordStrip">'+chips+'</div><div id="zoom"></div><div class="bar line"><h2>All timings</h2><div class="row tabs"><button data-kind="words" class="on">Words</button><button data-kind="phones">Phonemes</button></div></div><div class="tabular timingTable"></div><details><summary>Annotation details and storage</summary><p>Clip · '+esc(row.id)+'</p><p>R2 · '+esc(record.archive)+'</p><p>Aligned timing uses sample offsets at 24,000 samples per second. Pitch is the median over voiced frames. Unvoiced segments show a dash.</p><p>Pitch interval · '+ms(a.pitch_hop)+' · Mimi overlaps · '+record.mimi_map+' · EnCodec overlaps · '+record.encodec_map+'</p></details><p id="audioError"></p>'
  const timing=$('timing')
  const drawTable=kind=>{
   for(const b of timing.querySelectorAll('[data-kind]'))b.classList.toggle('on',b.dataset.kind===kind)
   const data=kind==='words'?words:phones
   timing.querySelector('.timingTable').innerHTML='<table><thead><tr><th>Word</th>'+(kind==='phones'?'<th>Phone</th>':'')+'<th>Start (s)</th><th>End (s)</th><th>Duration</th><th>Pitch</th><th>Energy</th></tr></thead><tbody>'+data.map((v,k)=>'<tr><td><button data-play="'+kind+'" data-idx="'+k+'">▶ '+esc(kind==='words'?v.text:words[v.word]?.text||'—')+'</button></td>'+(kind==='phones'?'<td>'+esc(v.symbol)+'</td>':'')+'<td>'+secs(v.start)+'</td><td>'+secs(v.end)+'</td><td>'+ms(v.end-v.start)+'</td><td>'+fixed(v.pitch?.median,'Hz')+'</td><td>'+fixed(v.dbfs,'dBFS')+'</td></tr>').join('')+'</tbody></table>'
  }
  let selected=-1,decoded,chart
  function select(k){
   if(k===selected||!words[k])return
   selected=k
   const w=words[k];chart?.highlight(w)
   for(const b of timing.querySelectorAll('[data-word]'))b.classList.toggle('chosen',+b.dataset.word===k)
   $('zoom').innerHTML='<div class="bar"><button data-play="words" data-idx="'+k+'">▶ '+esc(w.text)+'</button><small>'+secs(w.start)+' – '+secs(w.end)+' s · '+ms(w.end-w.start)+'</small></div><div class="phones">'+phones.map((p,j)=>p.word===k?'<button data-play="phones" data-idx="'+j+'" style="flex-grow:'+Math.max(1,(p.end-p.start)/240)+'"><b>'+esc(p.symbol)+'</b><small>'+secs(p.start)+' – '+secs(p.end)+' s</small><small>'+ms(p.end-p.start)+' · '+fixed(p.dbfs,'dBFS')+'</small></button>':'').join('')+'</div>'
  }
  drawTable('words');select(row.original!==undefined&&row.issue==='trailing_audio'?words.length-1:0)
  let sequence=0
  const decode=()=>fetch(url+'.wav').then(r=>{if(!r.ok)throw Error();return r.arrayBuffer()}).then(async b=>{
   if(token!==activeClip)throw Error()
   if(recordingUrl)URL.revokeObjectURL(recordingUrl)
   recordingUrl=URL.createObjectURL(new Blob([b],{type:'audio/wav'}))
   const loaded=new Promise((resolve,reject)=>{
    audio.addEventListener('loadedmetadata',resolve,{once:true})
    audio.addEventListener('error',reject,{once:true})
   })
   audio.src=recordingUrl
   const [buffer]=await Promise.all([new OfflineAudioContext(1,1,24000).decodeAudioData(b),loaded])
   return buffer
  })
  decoded=decode()
  decoded.then(wave=>{
   if(token!==activeClip)return
   chart=alignmentWave($('wave'),wave,row,a,audio,select,play,t=>{sequence++;stopSegment();audio.currentTime=t/24000})
   if(!row.issue)chart.highlight(words[selected])
   if(row.original!==undefined)box.querySelectorAll('[data-preview]').forEach(b=>{
    b.disabled=false
    b.onclick=()=>{
     const front=row.issue==='leading_audio', edge=b.dataset.preview==='original'?row.original:row.proposed
     const start=front?edge:row.word_start,end=front?row.word_end:edge
     const range=b.dataset.preview==='context'?{start:Math.max(0,row.start-14400),end:Math.min(row.samples,row.end+14400)}:{start,end}
     play({...range,text:b.textContent})
    }
   })
  }).catch(()=>{if(token===activeClip){decoded=null;$('wave').textContent='Could not decode waveform. Select the sample to retry.'}})

  async function play(v){
   const seq=++sequence
   audio.pause();stopSegment()
   try{
    audioContext ||= new AudioContext({sampleRate:24000})
    await audioContext.resume()
    decoded ||= decode()
    const wave=await decoded
    if(token!==activeClip||seq!==sequence)return
    segmentNode=audioContext.createBufferSource();segmentNode.buffer=wave;segmentNode.connect(audioContext.destination)
    segmentNode.start(0,v.start/24000,(v.end-v.start)/24000);chart?.segment(segmentNode,v)
   }catch{decoded=null;if(token===activeClip)$('audioError').textContent='Segment playback unavailable. Try the full recording.'}
  }
  timing.onclick=e=>{
   const b=e.target.closest('button');if(!b)return
   const d=b.dataset
   if(d.kind)drawTable(d.kind)
   if(d.word!==undefined){select(+d.word);audio.pause();audio.currentTime=words[+d.word].start/24000;stopSegment();sequence++;chart?.highlight(words[+d.word])}
   if(d.play){const v=a[d.play][+d.idx];select(d.play==='words'?+d.idx:v.word);play(v)}
  }
  audio.onplay=()=>{sequence++;stopSegment()}
  function syncPlay(){
   if(token!==activeClip||audio.paused)return
   const t=audio.currentTime*24000,k=words.findIndex(x=>x.start<=t&&t<x.end)
   chart?.move(t,true);if(k>=0)select(k)
   for(const b of timing.querySelectorAll('.phones button')){
    const p=phones[+b.dataset.idx];b.classList.toggle('sounding',p.start<=t&&t<p.end)
   }
   requestAnimationFrame(syncPlay)
  }
  audio.onplaying=syncPlay
 }catch{if(token===activeClip)$('timing').textContent='Timing data could not be verified for this clip.'}
}

function alignmentWave(host,wave,row,a,audio,select,play,seek){
 const samples=wave.getChannelData(0),n=row.samples
 if(wave.sampleRate!==24000||samples.length!==n)throw Error('Unexpected audio length')
 const ms=x=>Number((x/24).toFixed(2))+' ms'
 let viewStart=0,span=n,selected=a.words[0],playhead=0,follow=true
 const controls='<div class="bar"><h2>Waveform</h2><div class="row waveTools"><button data-scale="all">Full clip</button><button data-scale="word">Zoom to word</button><button data-scale="out" aria-label="Zoom out">−</button><button data-scale="in" aria-label="Zoom in">+</button></div></div>'
 host.innerHTML=controls+'<div class="waveLabels"><small><i class="dot"></i>Words</small><small><i class="dot"></i>Phonemes</small><small id="spanTime"></small></div><div class="wavePanel"><div class="waveRuler"></div><canvas tabindex="0" aria-label="Waveform. Click to seek or use arrow keys." role="slider" aria-valuemin="0" aria-valuemax="'+secs(n)+'"></canvas><div class="waveShade"></div><div class="wordTrack"></div><div class="phoneTrack"></div><i class="waveHead"></i></div><input type="range" class="wavePan" aria-label="Scroll along recording" min="0" step="24" value="0"><div class="bar waveReadout"><button id="wavePlay">▶ Selection</button><span id="waveDetails"></span></div><small>Pinch to zoom. Click the waveform to seek or a segment to play it.</small>'
 const find=s=>host.querySelector(s),canvas=find('canvas'),ctx=canvas.getContext('2d'),head=find('.waveHead'),shade=find('.waveShade'),pan=find('.wavePan')
 const energy=v=>Number.isFinite(v.dbfs)?v.dbfs.toFixed(1)+' dBFS':'—'
 const title=v=>(v.text??v.symbol)+' · '+secs(v.start)+' – '+secs(v.end)+' s · '+ms(v.end-v.start)+' · '+energy(v)
 const percent=x=>100*(x-viewStart)/span
 const clamp=(x,low,high)=>Math.max(low,Math.min(high,x))
 function highlight(v){
  selected=v
  const a=clamp(percent(v.start),0,100),b=clamp(percent(v.end),0,100)
  shade.style.left=a+'%';shade.style.width=(b-a)+'%'
  for(const el of host.querySelectorAll('[data-tier]'))el.classList.toggle('picked',el.segment===v)
  find('#waveDetails').textContent=title(v)
 }
 function move(t,auto=false){
  playhead=clamp(t,0,n)
  if(auto&&follow&&span<n&&(playhead<viewStart||playhead>viewStart+span)){viewStart=clamp(Math.round(playhead-span*.12),0,n-span);renderWave()}
  const x=percent(playhead)
  head.hidden=x<0||x>100;head.style.left=x+'%'
  canvas.setAttribute('aria-valuenow',secs(playhead))
 }
 function renderWave(){
  const width=canvas.clientWidth
  if(!width)return
  const scale=window.devicePixelRatio||1,high=canvas.clientHeight
  canvas.width=Math.round(width*scale);canvas.height=Math.round(high*scale)
  ctx.setTransform(scale,0,0,scale*high/120,0,0)
  ctx.fillStyle='#59446b';ctx.fillRect(0,60,width,1)
  const step=[.01,.02,.05,.1,.2,.25,.5,1,2,5,10,30].find(x=>x*24000*width/span>=64)||60
  const ruler=find('.waveRuler');ruler.replaceChildren()
  for(let j=Math.ceil(viewStart/(24000*step));j*step*24000<viewStart+span;j++){
   const x=percent(j*step*24000)*width/100
   if(x<width-44){const tick=document.createElement('span');tick.style.left=x+'px';tick.textContent=(j*step).toFixed(step<.1?2:1)+'s';ruler.append(tick)}
   ctx.fillStyle='#30302e';ctx.fillRect(x,0,1,120)
  }
  for(const w of a.words){
   const x=percent(w.start)*width/100
   if(x>=0&&x<width){ctx.fillStyle='#59446b';ctx.fillRect(x,0,1,120)}
  }
  ctx.fillStyle='#e5cdfb'
  for(let j=0;j<width;j++){
   const start=viewStart+Math.floor(j*span/width),end=Math.min(n,viewStart+Math.ceil((j+1)*span/width))
   let min=0,max=0
   for(let i=start;i<end;i++){min=Math.min(min,samples[i]);max=Math.max(max,samples[i])}
   ctx.fillRect(j,60-59*max,1,Math.max(.75,(max-min)*59))
  }
  if(row.original!==undefined){
   for(const [t,color] of [[row.original,'#ffda44'],[row.proposed,'#cca4ff']]){
    if(t===row.original&&color==='#cca4ff')continue
    ctx.fillStyle=color;ctx.fillRect(percent(t)*width/100-1,0,2,120)
   }
  }
  for(const [kind,track] of [['words',find('.wordTrack')],['phones',find('.phoneTrack')]]){
   track.replaceChildren()
   a[kind].forEach((v,i)=>{
    if(v.end<=viewStart||v.start>=viewStart+span)return
    const lo=Math.max(0,percent(v.start)),hi=Math.min(100,percent(v.end)),pixels=(hi-lo)*width/100
    const el=document.createElement('button')
    el.segment=v;el.dataset.tier=kind;el.title=title(v);el.setAttribute('aria-label',title(v))
    el.style.left=lo+'%';el.style.width=(hi-lo)+'%'
    el.innerHTML=(pixels>=13?'<b>'+esc(v.text??v.symbol)+'</b>':'')+(pixels>=41?'<small>'+ms(v.end-v.start)+'</small>':'')+(kind==='phones'&&pixels>=62?'<small>'+energy(v)+'</small>':'')
    el.onclick=()=>{select(kind==='words'?i:v.word);highlight(v);move(v.start);play(v)}
    el.onpointerenter=()=>find('#waveDetails').textContent=title(v)
    el.onpointerleave=()=>find('#waveDetails').textContent=title(selected)
    track.append(el)
   })
  }
  pan.max=n-span;pan.value=viewStart;pan.hidden=n===span
  find('#spanTime').textContent=secs(viewStart)+' – '+secs(viewStart+span)+' s'
  find('[data-scale="out"]').disabled=span===n
  find('[data-scale="in"]').disabled=span<=Math.min(n,2400)
  highlight(selected);move(playhead)
 }
 // Keep the same audio sample under the midpoint of the pinch.
 const panel=find('.wavePanel')
 const fraction=x=>{
  const box=canvas.getBoundingClientRect()
  return clamp((x-box.left)/box.width,0,1)
 }
 function magnify(anchor,position,nextSpan){
  span=clamp(Math.round(nextSpan),Math.min(n,2400),n)
  viewStart=clamp(Math.round(anchor-position*span),0,n-span)
  follow=false;renderWave()
 }
 let gesture=null,blockClickUntil=0
 const fingers=new Map()
 const pair=()=>{
  const [a,b]=[...fingers.values()]
  return {dist:Math.max(1,Math.hypot(a.x-b.x,a.y-b.y)),pos:fraction((a.x+b.x)/2)}
 }
 panel.addEventListener('pointerdown',e=>{
  if(e.pointerType!=='touch')return
  fingers.set(e.pointerId,{x:e.clientX,y:e.clientY})
  if(fingers.size===2){
   for(const id of fingers.keys())panel.setPointerCapture(id)
   const {dist,pos}=pair()
   gesture={type:'touch',anchor:viewStart+pos*span,dist,span}
   e.preventDefault()
  }
 })
 panel.addEventListener('pointermove',e=>{
  if(!fingers.has(e.pointerId))return
  fingers.set(e.pointerId,{x:e.clientX,y:e.clientY})
  if(gesture?.type!=='touch'||fingers.size!==2)return
  e.preventDefault()
  const {dist,pos}=pair()
  magnify(gesture.anchor,pos,gesture.span*gesture.dist/dist)
 })
 function release(e){
  if(!fingers.delete(e.pointerId))return
  if(gesture?.type==='touch'&&fingers.size<2){gesture=null;blockClickUntil=performance.now()+400}
 }
 for(const evt of ['pointerup','pointercancel','lostpointercapture'])panel.addEventListener(evt,release)
 panel.addEventListener('click',e=>{
  if(performance.now()<blockClickUntil){e.preventDefault();e.stopImmediatePropagation()}
 },true)
 panel.addEventListener('wheel',e=>{
  if(!e.ctrlKey)return
  e.preventDefault()
  if(gesture)return
  const pos=fraction(e.clientX)
  magnify(viewStart+pos*span,pos,span*Math.exp(clamp(e.deltaY*(e.deltaMode?0.12:0.012),-1,1)))
 },{passive:false})
 panel.addEventListener('gesturestart',e=>{
  e.preventDefault()
  if(fingers.size>=2)return
  const pos=fraction(e.clientX)
  gesture={type:'safari',anchor:viewStart+pos*span,span}
 },{passive:false})
 panel.addEventListener('gesturechange',e=>{
  e.preventDefault()
  if(gesture?.type==='safari'&&e.scale>0)magnify(gesture.anchor,fraction(e.clientX),gesture.span/e.scale)
 },{passive:false})
 panel.addEventListener('gestureend',e=>{
  e.preventDefault()
  if(gesture?.type==='safari')gesture=null
 },{passive:false})
 function zoom(center,length){
  span=clamp(Math.round(length),Math.min(n,2400),n)
  viewStart=clamp(Math.round(center-span/2),0,n-span);follow=true;renderWave()
 }
 host.querySelectorAll('[data-scale]').forEach(b=>b.onclick=()=>{
  const action=b.dataset.scale
  const w=selected.text!==undefined?selected:a.words[selected.word]||selected
  if(action==='word')zoom((w.start+w.end)/2,(w.end-w.start)*1.3)
  else if(action==='all')zoom(n/2,n)
  else zoom(selected.end<viewStart||selected.start>viewStart+span?viewStart+span/2:(selected.start+selected.end)/2,span*(action==='in'?.5:2))
 })
 pan.oninput=()=>{follow=false;viewStart=clamp(+pan.value,0,n-span);renderWave()}
 function jump(t){
  follow=true;seek(t);move(t,true)
  const k=a.words.findIndex(x=>x.start<=t&&t<x.end)
  if(k>=0){select(k);highlight(a.words[k])}
 }
 canvas.onclick=e=>jump(Math.round(viewStart+e.offsetX*span/canvas.clientWidth))
 canvas.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();jump(clamp(playhead+(e.key==='ArrowLeft'?-1200:1200),0,n))}}
 find('#wavePlay').onclick=()=>play(selected)
 let drag=null
 const sampleAt=x=>clamp(Math.round(viewStart+fraction(x)*span),0,n)
 function selection(start,end,text,dbfs){
  if(!Number.isFinite(dbfs)){
   let sum=0
   for(let i=start;i<end;i++)sum+=samples[i]**2
   dbfs=10*Math.log10(Math.max(1e-12,sum/(end-start)))
  }
  return {start,end,text,dbfs}
 }
 canvas.addEventListener('pointerdown',e=>{
  if(e.button!==0||fingers.size>1)return
  drag={id:e.pointerId,x:e.clientX,start:sampleAt(e.clientX)}
  canvas.setPointerCapture(e.pointerId)
 })
 canvas.addEventListener('pointermove',e=>{
  if(!drag||drag.id!==e.pointerId||fingers.size>1||gesture||Math.abs(e.clientX-drag.x)<3)return
  const end=sampleAt(e.clientX)
  if(end===drag.start)return
  if(!drag.moved){seek(drag.start);audio.pause();drag.moved=true}
  const region=selection(Math.min(drag.start,end),Math.max(drag.start,end),'Selection')
  highlight(region);move(region.start)
 })
 function endDrag(e){
  if(!drag||drag.id!==e.pointerId)return
  if(drag.moved)blockClickUntil=performance.now()+250
  drag=null
 }
 for(const type of ['pointerup','lostpointercapture','pointercancel'])canvas.addEventListener(type,endDrag)
 const resize=new ResizeObserver(()=>{if(host.isConnected)renderWave();else resize.disconnect()})
 resize.observe(canvas)
 audio.addEventListener('seeked',()=>move(audio.currentTime*24000,true))
 audio.addEventListener('timeupdate',()=>{if(!segmentNode)move(audio.currentTime*24000,true)})
 audio.addEventListener('play',()=>{follow=true})
 zoom(a.words[0].start,Math.min(n,Math.max(24000,canvas.clientWidth*78)))
 if(row.issue){
  const flag=selection(row.start,row.end,row.issue==='asr_review'?'Full recording':'Flagged audio',row.segment_db)
  const focus=()=>{
   zoom((flag.start+flag.end)/2,Math.max(36000,(flag.end-flag.start)*3))
   highlight(flag);move(flag.start)
  }
  const reset=document.createElement('button');reset.textContent=row.issue==='asr_review'?'Select full recording':'Show flag'
  reset.onclick=focus;find('.waveTools').prepend(reset);focus()
 }
 return {highlight,move,segment(node,v){
  const begin=audioContext.currentTime
  highlight(v);follow=true
  const paint=()=>{
   if(node!==segmentNode||!host.isConnected)return
   move(Math.min(v.end,v.start+(audioContext.currentTime-begin)*24000),true)
   requestAnimationFrame(paint)
  }
  node.onended=()=>{if(segmentNode===node){segmentNode=null;move(v.end)}}
  paint()
 }}
}
