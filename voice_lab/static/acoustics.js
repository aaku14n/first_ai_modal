// Per-recording measurements are computed once from the saved WAVs.
function showAcoustics(panels){
 const existing=$('acousticCompare')
 if(!panels?.length){existing?.closeAudio?.();existing?.remove();return}
 const stamp=JSON.stringify(panels.map(p=>[p.round,...p.clips.map(c=>[c.id,c.saved])]))
 if(existing?.dataset.stamp===stamp)return
 existing?.closeAudio?.()
 existing?.remove()
 const root=document.createElement('section')
 root.id='acousticCompare'
 root.dataset.stamp=stamp
 $('plotDeck').append(root)
 root.innerHTML='<h2>05 · Recording comparison</h2><p>Loading measurements…</p>'
 fetch('/api/syspin-large-acoustics',{cache:'no-store'}).then(res=>{
  if(!res.ok)throw Error('No measurements')
  return res.json()
 }).then(data=>{
  if(!root.isConnected)return
  const clips=data.clips
  if(!clips.every((c,i)=>panels.every(p=>p.clips[i]?.id===c.id && c.items.some(v=>v.step===String(p.step)))))throw Error('Different recordings')
  let ci=0,reference=0,focus=2,order='time',offset=0
  const count=8, number=(n,d=1)=>Number.isFinite(n)?n.toFixed(d):'—'
  const delta=(a,b)=>Number.isFinite(a)&&Number.isFinite(b)?a-b:null
  const mean=xs=>xs.length?xs.reduce((a,b)=>a+b,0)/xs.length:null
  const difference=(x,y,k)=>k==='f0'?(x.f0&&y.f0?12*Math.log2(x.f0/y.f0):null):delta(x[k],y[k])
  const gaps=(v,base,k)=>v.phones.map((p,i)=>difference(p,base.phones[i],k)).filter(Number.isFinite).map(Math.abs)
  const gapCell=(v,base,k)=>{
   if(v===base)return '<td class="aq-muted">—</td>'
   const vals=gaps(v,base,k)
   return '<td class="aq-gap" title="Mean absolute difference across '+vals.length+' of '+v.phones.length+' phonemes">'+number(mean(vals),k==='ms'?0:1)+'</td>'
  }
  const pick=(name,i,txt,active)=>'<button type="button" data-'+name+'="'+i+'" aria-pressed="'+active+'">'+esc(txt)+'</button>'
  const play=(i,label,idx=-1)=>'<button type="button" class="aq-play" data-play="'+i+'" data-phone="'+idx+'" aria-label="Play '+esc(label)+'" aria-pressed="false" title="Play '+esc(label)+'">▶</button>'
  const signed=(d,digits=1)=>Math.abs(d)<0.5*Math.pow(10,-digits)?'0':(d>0?'+':'−')+number(Math.abs(d),digits)
  function pair(a,b,k){
   const d=difference(b,a,k), digits=k==='level'||k==='hnr'?1:0
   const warn=k==='f0'&&Math.abs(d)>=10
   return '<td'+(warn?' class="aq-uncertain" title="Large jump. A pitch tracker may pick a different harmonic. Listen to confirm."':'')+'><span class="aq-muted">'+number(a[k],digits)+'</span> → '+number(b[k],digits)+
    (d===null?'':' <small>'+signed(d,k==='ms'?0:1)+(k==='f0'?' st':'')+(warn?' *':'')+'</small>')+'</td>'
  }
  let playing=null,context
  const cache=new Map()
  function stop(){
   if(!playing)return
   const {source,button}=playing
   playing=null
   if(source){source.onended=null;source.stop();source.disconnect()}
   button.textContent='▶'
   button.setAttribute('aria-pressed','false')
  }
  root.stopAudio=stop
  root.closeAudio=()=>{stop();context?.close();cache.clear()}
  async function listen(button){
   const same=playing?.button===button
   stopCheckpointAudio()
   if(same)return
   const c=clips[ci],v=c.items[+button.dataset.play],p=v.phones[+button.dataset.phone]
   const url='/api/syspin-large-samples/'+v.step+'/'+c.num+'.wav'
   const request={button}
   playing=request
   root.querySelector('.aq-status').textContent=''
   button.setAttribute('aria-pressed','true')
   button.textContent='Ⅱ'
   try{
    context??=new AudioContext()
    await context.resume()
    if(!cache.has(url)){
     const res=await fetch(url)
     if(!res.ok)throw Error('Unavailable audio')
     const buffer=await context.decodeAudioData(await res.arrayBuffer())
     cache.set(url,buffer)
    }
    if(playing!==request)return
    const source=context.createBufferSource()
    source.buffer=cache.get(url)
    source.connect(context.destination)
    source.onended=()=>{if(playing===request)stop()}
    const start=p?Math.max(0,p.start/1000-.22):0
    const end=p?Math.min(source.buffer.duration,p.end/1000+.22):source.buffer.duration
    source.start(0,start,end-start)
    request.source=source
   }catch(e){
    if(playing===request){stop();root.querySelector('.aq-status').textContent='Playback failed. Try again.'}
   }
  }
  function draw(){
   stop()
   const c=clips[ci],base=c.items[reference],v=c.items[focus]
   const list=c.phones.map((p,i)=>({i,p,a:base.phones[i],b:v.phones[i]}))
   if(order!=='time'){
    const score=r=>{const d=difference(r.b,r.a,order);return d===null?-1:Math.abs(d)}
    list.sort((a,b)=>score(b)-score(a)||a.i-b.i)
   }
   const summary=c.items.map((x,i)=>'<tr class="'+(i===reference?'aq-base':i===focus?'aq-current':'')+'"><td>'+
    play(i,x.label)+' '+(i===reference?'<b>'+esc(x.label)+'</b>':pick('inspect',i,x.label,i===focus))+
    '</td><td>'+number(x.medianMs,0)+'</td>'+gapCell(x,base,'ms')+'<td>'+number(x.pauseMs,0)+'</td><td>'+number(x.f0)+'</td>'+
    gapCell(x,base,'f0')+'<td>'+number(x.rms)+'</td>'+gapCell(x,base,'level')+'<td>'+number(x.hnr)+'</td><td>'+number(x.voiced)+'%</td></tr>').join('')
   const detail=list.slice(offset,offset+count).map(({i,p,a,b})=>{
    const label='phoneme '+(i+1)+' in '+p.word
    return '<tr><td><span class="aq-muted">'+(i+1)+'</span> <b lang="hi">'+esc(p.word)+'</b> /'+esc(p.symbol)+'/</td><td>'+
     play(reference,base.label+' '+label,i)+' '+play(focus,v.label+' '+label,i)+'</td><td>'+number(a.start/1000,2)+' s</td><td>'+p.planned+'</td>'+
     pair(a,b,'ms')+pair(a,b,'f0')+pair(a,b,'level')+pair(a,b,'hnr')+'</tr>'
   }).join('')
   const opts=[['time','Time order'],['ms','Largest duration gap'],['f0','Largest pitch gap'],['level','Largest energy gap'],['hnr','Largest HNR gap']]
   root.innerHTML=`
    <div class="bar aq-toolbar"><h2>05 · Recording comparison</h2>
     <a href="http://127.0.0.1:8868/large8?clip=${c.num}&amp;round=${Number(v.step)/4683||data.rounds[0]}" target="_blank" rel="noopener" style="color:var(--lilac)">Open layer mixer ↗</a>
     <div class="aq-buttons">${clips.map((clip,i)=>pick('clipnum',i,'Clip '+clip.num,ci===i)).join('')}</div>
     <label>Compare with <select class="aq-ref">${c.items.slice(0,2).map((x,i)=>'<option value="'+i+'" '+(i===reference?'selected':'')+'>'+esc(x.label)+'</option>').join('')}</select></label>
    </div>
    <div lang="hi" class="aq-transcript">${esc(c.text)}</div>
    <div class="aq-scroll"><table aria-label="Recording comparison"><thead><tr>
    <th>Recording</th><th>Phoneme<br>median ms</th><th>Duration<br>gap ms</th><th>Pauses<br>total ms</th><th>Pitch<br>median Hz</th><th>Pitch gap<br>semitones</th><th>Energy<br>RMS dBFS</th><th>Energy<br>gap dB</th><th>Harmonicity<br>HNR dB</th><th>Voiced<br>time</th>
    </tr></thead><tbody>${summary}</tbody></table></div>
    <div class="aq-note">Choose a recording name to inspect its phonemes below. Gaps are mean absolute differences from ${esc(base.label)} across comparable phonemes. Smaller gaps mean closer agreement.</div>
    <div class="bar aq-toolbar"><h3>Phonemes · ${esc(base.label)} → ${esc(v.label)}</h3>
     <label>Sort by <select class="aq-order">${opts.map(([k,s])=>'<option value="'+k+'" '+(k===order?'selected':'')+'>'+s+'</option>').join('')}</select></label>
     <div class="aq-buttons"><button data-move="-1" aria-label="Previous phonemes" ${offset===0?'disabled':''}>‹</button>
     <span>${offset+1}–${Math.min(list.length,offset+count)} of ${list.length}</span>
     <button data-move="1" aria-label="Next phonemes" ${offset+count>=list.length?'disabled':''}>›</button></div>
    </div>
    <div class="aq-note">Play left for ${esc(base.label)} and right for ${esc(v.label)}. Each excerpt includes 220 ms of context on both sides. An asterisk marks a pitch jump of at least 10 semitones. Listen to check for a pitch-tracking error.</div>
    <div class="aq-scroll"><table aria-label="Phoneme comparison"><thead><tr><th>Word &amp; sound</th><th>Listen</th><th>Ref. start</th><th>Plan ms</th><th>Duration ms</th><th>Pitch Hz</th><th>Relative energy dB</th><th>HNR dB</th></tr></thead><tbody>${detail}</tbody></table></div>
    <span class="aq-status" role="status"></span>
    <details><summary>How to read the measurements</summary>
    <p>All rounds use the original duration plan. The Hindi forced aligner estimates boundaries independently in each WAV against the same expected phonemes. Estimates use 10 ms steps and can be unreliable for distorted speech. They do not verify pronunciation. Pauses count internal gaps of at least 80 ms.</p>
    <p>Praat measures pitch and harmonicity every 10 ms. Pitch is median voiced F0 from 65 to 500 Hz. Pitch differences use semitones (st). HNR is the median harmonics-to-noise ratio over voiced frames. A dash indicates insufficient voiced data or the reference row. Higher HNR indicates a more periodic signal and does not guarantee natural speech.</p>
    <p>Playback levels were normalized separately. The energy gap compares each phoneme’s level relative to its recording’s RMS, reducing the effect of overall gain. The analysis excludes final codec padding. These measurements describe differences, not a listening score.</p></details>`
  }
  root.onclick=e=>{
   const btn=e.target.closest('button')
   if(!btn)return
   const d=btn.dataset
   if('play' in d){listen(btn);return}
   if('clipnum' in d)ci=Number(d.clipnum)
   if('inspect' in d)focus=Number(d.inspect)
   offset='move' in d?offset+count*Number(d.move):0
   draw()
  }
  root.onchange=e=>{
   if(e.target.matches('.aq-order'))order=e.target.value
   if(e.target.matches('.aq-ref')){
    if(focus===+e.target.value)focus=reference
    reference=+e.target.value
   }
   offset=0
   draw()
  }
  draw()
 }).catch(()=>{if(root.isConnected){root.innerHTML='<h2>05 · Recording comparison</h2><p>Measurements are unavailable for these recordings.</p>'}})
}
