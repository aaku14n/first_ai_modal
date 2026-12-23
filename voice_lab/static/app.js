const speakerID=new URLSearchParams(location.search).get('speaker')
const $=s=>document.getElementById(s),fmt=(n,d=2)=>Number.isFinite(n)?n.toLocaleString('en-US',{maximumFractionDigits:d}):'—',esc=s=>String(s??'').replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';'),clock=t=>t?new Date(t*1000).toLocaleString('en-IN',{timeZone:'Asia/Kolkata',hour12:true,day:'numeric',month:'short',hour:'numeric',minute:'2-digit'}):'—',now=()=>Date.now()/1000
const sources=['SYSPIN','Studio','Rasa','IndicVoices-R'],colors=['#ad6bf5','#ffdb40','#dac2fb','#ff82ab']
const tabs={Speakers:3,Languages:2,Styles:5,Batches:0}
let db,page=speakerID?'Samples':location.hash==='#training'?'Training':location.hash==='#speakers'?'Speakers':'Datasets',tab='Speakers',filters={},search='',sort=2,desc=true,offset=0,items=[],summary=[],limit=([10,50,100,Infinity].includes(Number(localStorage.getItem('labRows')))?Number(localStorage.getItem('labRows')):10)
function pageSize(label){
 return '<label class="pageSize">Rows per page <select aria-label="'+label+' rows per page" data-limit="1">'+[10,50,100,Infinity].map(n=>'<option value="'+n+'" '+(limit===n?'selected':'')+'>'+(n===Infinity?'All':n)+'</option>').join('')+'</select></label>'
}
document.addEventListener('change',e=>{
 if(!e.target.dataset.limit)return
 limit=Number(e.target.value);localStorage.setItem('labRows',String(limit))
 offset=rankOffset=0
 if(page==='Speakers')render();else if(page==='Training'){runOffset=0;drawRuns()}else table()
})
function sum(rs,col){return rs.reduce((a,r)=>a+r[col],0)}
const uniq=(rs,c)=>Array.from(new Set(rs.map(r=>r[c]).filter(Boolean))).sort(),hours=n=>n/86400000,dur=n=>hours(n)>=1?hours(n).toFixed(2)+' h':(n/1440000).toFixed(1)+' min'
const card=(a,b,c)=>'<div class="card"><span class="dim">'+a+'</span><div>'+b+'</div><small>'+c+'</small></div>'
function track(n,total,col){return '<div class="track"><i style="width:'+Math.max(0,Math.min(100,100*n/(total||1)))+'%;background:'+col+'"></i></div>'}
const names={spk_0001:'SYSPIN Female',spk_0003:'SYSPIN Male',rasa_hi_female:'Rasa Female',rasa_hi_male:'Rasa Male'}
function voice(k,r){return names[k]||(k.startsWith('spk_abk')?'ABK '+k.slice(-3):k.startsWith('ivr_hi_')?'IV-R · '+r[9]:k||'Unassigned')}
const ready=n=>['transcripts','annotations','mimi-8','encodec-12k','samples'].every(k=>db.storage[n]?.[k])&&(/-(rasa|indicvoices)-/.test(n)||!!db.storage[n]?.audio)
const minSpeakerSamples=5*60*24000
function init(){
 $('pages').innerHTML=['Datasets','Speakers','Training','Preparation'].map(a=>'<button data-page="'+a+'" class="'+(page===a?'on':'')+'">'+a+'</button>').join('')
 $('filters').innerHTML=['Datasets','Speakers'].includes(page)?[[1,'sources'],[2,'languages'],[4,'genders'],[5,'styles'],[6,'splits']].map(([i,n])=>'<select aria-label="'+n+'" data-col="'+i+'"><option value="">All '+n+'</option>'+uniq(db.groups,i).map(v=>'<option '+(filters[i]===v?'selected':'')+'>'+esc(v)+'</option>').join('')+'</select>').join('')+'<button id="reset">Reset</button>':''
 render()
}
function render(){
 const monitor=$('trainingMonitor')
 monitor.hidden=page!=='Training'
 if(monitor.hidden)stopCheckpointAudio()
 document.body.classList.toggle('training',!monitor.hidden)
 if(!monitor.hidden){$('title').replaceChildren();return training()}
 if(page==='Samples')return speakerPage(speakerID)
 $('title').innerHTML='<div class="bar"><div><h1>'+({Speakers:'Speaker coverage',Datasets:'Dataset explorer',Training:'Training runs',Preparation:'Data preparation'})[page]+'</h1><p>'+({Speakers:'Recorded hours before quality checks. Select a name for samples and timings.',Datasets:'Approved Hindi training data and remaining checks by source.',Training:'Live updates and past executions across connected machines.',Preparation:'Audio conversion, alignment, encoding and private storage.'})[page]+'</p></div><small>Updated '+clock(db.at)+' IST</small></div>'
 if(page==='Preparation')return prep()
 const rows=db.groups.filter(r=>Object.entries(filters).every(([k,v])=>!v||r[k]===v))
 if(page==='Speakers')return speakerView(rows)
 const total=sum(rows,8),clips=sum(rows,7),speakers=uniq(rows,3).length,lang=uniq(rows,2),batches=uniq(rows,0)
 const q=eligibility(rows),counts=sources.map(n=>q.bySource[n]||0)
 const n=batches.filter(ready).length,un=sum(rows.filter(r=>!r[3]),7)
 let dist='<div class="dist">'+counts.map((c,i)=>c?'<i style="background:'+colors[i]+';flex:'+c+'"></i>':'').join('')+'</div><div class="legend">'+counts.map((c,i)=>'<div class="bar"><span><i class="dot" style="background:'+colors[i]+'"></i>'+sources[i]+'</span><b>'+dur(c)+'</b></div>').join('')+'</div>'
 let assets=['transcripts','annotations','mimi-8','encodec-12k'].map(k=>batches.filter(b=>db.storage[b]?.[k]).length)
 $('content').innerHTML=eligiblePanel(rows,q)+'<div class="grid">'+card('Eligible clips',fmt(q.clips),fmt(q.speakers)+' eligible speaker IDs')+card('Recordings',fmt(clips),fmt(un)+' without a speaker ID')+card('Speaker IDs',fmt(speakers),uniq(rows,5).filter(s=>s!=='Unlabeled').length+' style labels')+card('Complete R2 batches',n+' <span class="dim">/ '+batches.length+'</span>',db.storage_time?'Full batches · '+clock(db.storage_time):'Checking storage…')+'</div><div class="duo"><section><div class="bar"><h2>Eligible hours by source</h2><small>Hours</small></div>'+dist+'</section><section><div class="bar"><h2>Training files in R2</h2><small>Batches</small></div>'+['Transcripts','MFA annotations','Mimi codes','EnCodec codes'].map((k,i)=>'<div style="display:grid;grid-template-columns:130px 1fr 62px;gap:12px;align-items:center;margin-top:10px"><span>'+k+'</span>'+track(assets[i],batches.length,i<2?'#cca4ff':'#e5cdfb')+'<small style="text-align:right">'+assets[i]+' / '+batches.length+'</small></div>').join('')+'</section></div><section class="table"><div class="bar heading"><div class="row tabs">'+Object.keys(tabs).map(n=>'<button class="'+(n===tab?'on':'')+'" data-tab="'+n+'">'+n+'</button>').join('')+'</div><input id="search" type="search" placeholder="Search '+tab.toLowerCase()+'…" value="'+esc(search)+'"></div><div id="table"></div></section>'
 const map=new Map()
 for(const r of rows){const key=r[tabs[tab]];if(!map.has(key))map.set(key,[]);map.get(key).push(r)}
 if(tab==='Speakers')for(const [k,g] of map)if(!k||sum(g,10)<minSpeakerSamples)map.delete(k)
 summary=[...map].map(([id,g])=>({id,g,cells:[tab==='Speakers'?voice(id,g[0]):id,uniq(g,1).join(', '),sum(g,10),sum(g,7),tab==='Speakers'?uniq(g,4).join(', '):uniq(g,3).length,tab==='Styles'?uniq(g,2).join(', '):uniq(g,5).length,tab==='Batches'?(ready(id)?'Complete':(Object.keys(db.storage[id]||{}).length+' / 6')):uniq(g,0).length]}))
 table()
}
function table(){
 const heads=[tab.slice(0,-1).replace('Batche','Batch'),'Source','Eligible','All clips',tab==='Speakers'?'Gender':'Speakers',tab==='Styles'?'Language':'Styles',tab==='Batches'?'Files':'Batches']
 items=summary.filter(r=>[r.id,...r.cells].join(' ').toLowerCase().includes(search.toLowerCase())).sort((a,b)=>{const x=a.cells[sort],y=b.cells[sort];return (typeof x==='number'?x-y:String(x).localeCompare(y))*(desc?-1:1)})
 $('table').innerHTML='<div class="sizeRow">'+(tab==='Speakers'?'<small style="margin-right:auto">Showing speakers with at least 5 eligible minutes</small>':'')+pageSize(tab)+'</div><div class="tabular"><table><thead><tr>'+heads.map((h,i)=>'<th data-sort="'+i+'">'+h+(i===sort?(desc?' ↓':' ↑'):'')+'</th>').join('')+'</tr></thead><tbody>'+items.slice(offset,offset+limit).map(({cells},j)=>'<tr data-id="'+(offset+j)+'">'+cells.map((v,i)=>'<td>'+(i===2?dur(v):i===3?fmt(v):i===0?(tab==='Speakers'&&items[offset+j].id?'<a class="voiceName" href="'+sampleLink(items[offset+j].id)+'">'+esc(v)+'</a>':'<b>'+esc(v)+'</b>'):esc(v))+'</td>').join('')+'</tr>').join('')+'</tbody></table></div><div class="bar foot"><small>'+(!items.length?'No matches':(offset+1)+'–'+Math.min(offset+limit,items.length)+' of '+items.length+' · Select a row for details')+'</small><div class="row"><button data-step="-1" '+(!offset?'disabled':'')+'>Previous</button><button data-step="1" '+(offset+limit>=items.length?'disabled':'')+'>Next</button></div></div>'
}
function show(title,html){$('detail').innerHTML='<div class="bar"><h2>'+esc(title)+'</h2><button id="close">Close</button></div>'+html;if(!$('detail').open)$('detail').showModal()}
function details(x){const g=x.g;show(x.cells[0],'<p>'+dur(sum(g,10))+' training eligible · '+fmt(sum(g,7))+' recordings · '+dur(sum(g,8))+'</p><p>Styles</p>'+uniq(g,5).map(s=>'<div class="bar line">'+esc(s)+' <b>'+dur(sum(g.filter(r=>r[5]===s),8))+'</b></div>').join('')+'<p>Batch contents and samples</p>'+uniq(g,0).map(b=>'<div class="bar line"><span>'+esc(b)+'</span><button data-batch="'+b+'">View batch</button></div>').join(''))}
function prep(){
 const p=db.jobs.prepare||{},keys=['normalize','align','recognize','codes','iv_audit','indicvoices/align','indicvoices/recognize','indicvoices/codes']
 $('content').innerHTML='<section><h2>Processing on the A40</h2><p>'+clock(p.time)+' IST · '+esc(p.gpu?.split(" %")[0]||'—')+'% GPU usage</p>'+keys.map((k,i)=>{let n=p[k]?.clips||0,t=i<4?25713:26318;return '<div class="bar line">'+(i<4?'Rasa':'IndicVoices-R')+' · '+['24 kHz','MFA','Transcript check','Both codecs'][i%4]+'<span>'+fmt(n)+' / '+fmt(t)+'</span></div>'+track(n,t,i<4?'#e5cdfb':'#cca4ff')}).join('')+'<p>Google Cloud audio copied · '+(p.google?.uploaded??0)+' / 46 batches</p></section>'
}
document.addEventListener('click',e=>{
 if(e.target.closest('a'))return;const b=e.target.closest('button,th,tr[data-id]');if(!b)return
 const a=b.dataset
 if(a.page){if(page==='Samples'){activeClip++;stopSegment();$('recording')?.pause()}page=a.page;history.replaceState(null,'',page==='Speakers'?'#speakers':page==='Training'?'#training':'/');init()}
 if(a.tab){tab=a.tab;offset=0;search='';sort=tab==='Batches'?0:2;desc=sort===2;render()}
 if(b.id==='close')$('detail').close()
 if(b.id==='reset'){filters={};band=-1;query='';rankOffset=0;offset=0;search='';init()}
 if(a.sort){desc=sort===+a.sort?!desc:true;sort=+a.sort;offset=0;table()}
 if(a.step&&isFinite(limit)){offset+=limit*Number(a.step);table()}
 if(a.id){const obj=items[+a.id];if(tab==='Speakers'&&obj.id)location.assign(sampleLink(obj.id));else details(obj)}
 if(a.batch)batch(a.batch)
})
$('detail').onclose=()=>{$('detail').innerHTML=''}
document.addEventListener('change',e=>{if(e.target.dataset.col){filters[e.target.dataset.col]=e.target.value;offset=0;render()}})
document.addEventListener('input',e=>{if(e.target.id==='search'){search=e.target.value;offset=0;table()}})
async function poll(){try{let r=await fetch('/api/data');if(!r.ok)throw Error();let first=!db;db=await r.json();let fresh=now()-db.at<35;$('live').textContent=fresh?'●  PostgreSQL live':'●  Stale data';$('live').className=fresh?'':'warn';if(first)init();else if(page!=='Samples'&&!$('detail').open){if(page==='Training'||!document.activeElement.matches('input,select'))render();else if(document.querySelector('.qc')){const rows=db.groups.filter(r=>Object.entries(filters).every(([k,v])=>!v||r[k]===v));document.querySelector('.qc').outerHTML=eligiblePanel(rows)}}}catch(e){$('live').textContent='Database unavailable';$('live').className='warn';console.error(e)}}
poll();setInterval(poll,10000)

let measure=8,band=-1,rankOffset=0,query='',rankings=[],selection=''
const cuts=[0,.25,1,5,Infinity],bands=['Under 15 min','15 min – 1 h','1 – 5 h','5 h or more']
const tone=g=>colors[sources.indexOf(g[0][1])]||'#999'
function speakerView(rows){
 const groups=new Map()
 for(const r of rows)if(r[3]){
  if(!groups.has(r[3]))groups.set(r[3],[])
  groups.get(r[3]).push(r)
 }
 const all=[...groups].map(([id,g])=>({id,g,label:voice(id,g[0]),n:sum(g,7),len:sum(g,8),amount:sum(g,measure)})).sort((a,b)=>b.amount-a.amount||a.id.localeCompare(b.id))
 const match=(v,i)=>hours(v.len)>=cuts[i]&&hours(v.len)<cuts[i+1]
 const total=all.reduce((s,v)=>s+v.len,0)
 const bars=bands.map((_,i)=>all.filter(v=>match(v,i)).length)
 const top=all.map(v=>v.len).sort((a,b)=>b-a).slice(0,4).reduce((a,b)=>a+b,0)
 $('content').innerHTML=eligiblePanel(rows)+'<div class="grid">'+card('Speakers',fmt(all.length),fmt(sum(rows.filter(r=>!r[3]),7))+' unassigned clips excluded')+card('Speaker audio',dur(total),fmt(all.reduce((s,v)=>s+v.n,0))+' clips')+card('At least 5 hours',bars[3],(bars[2]+bars[3])+' with at least 1 hour')+card('Top four voices',total?(100*top/total).toFixed(1)+'%':'—','Share of labeled duration')+'</div>'+
 '<div class="voiceLayout"><section><div class="bar"><h2>Speaker comparison</h2><div class="row tabs">'+['Duration','Clips'].map((s,i)=>'<button data-measure="'+(8-i)+'" class="'+(measure===8-i?'on':'')+'">'+s+'</button>').join('')+'</div></div>'+
 '<div class="bar rankSearch"><input type="search" id="rankSearch" aria-label="Search speakers" placeholder="Find speaker or source…" value="'+esc(query)+'">'+pageSize('Chart')+'<small id="rankCount"></small></div><div id="ranks"></div></section>'+
 '<aside><section><div class="bar"><h2>Hours per speaker</h2><button class="clear" data-band="-1">All voices</button></div><p>Choose a range to filter the chart.</p>'+bands.map((label,i)=>'<button class="coverage '+(band===i?'selected':'')+'" data-band="'+i+'" aria-pressed="'+(band===i)+'"><span class="bar">'+label+'<b>'+bars[i]+'</b></span>'+track(bars[i],all.length,'#cca4ff')+'</button>').join('')+'</section><section id="focus"></section></aside></div>'
 function draw(){
  rankings=all.filter(v=>(band<0||match(v,band))&&[v.id,v.label,v.g[0][1],v.g[0][9]].join(' ').toLowerCase().includes(query.trim().toLowerCase()))
  if(rankOffset>=rankings.length)rankOffset=0
  const vis=rankings.slice(rankOffset,rankOffset+limit),max=rankings[0]?.amount||1
  if(!vis.some(v=>v.id===selection))selection=vis[0]?.id
  $('rankCount').textContent=rankings.length?(rankOffset+1)+'–'+(rankOffset+vis.length)+' of '+rankings.length+' speakers':'No matches'
  $('ranks').innerHTML=vis.map((v,i)=>'<button class="speakerBar" data-rank="'+(rankOffset+i)+'" aria-pressed="'+(selection===v.id)+'"><span><b class="voiceName">'+esc(v.label)+'</b><small>'+esc(v.g[0][1])+' · '+esc(v.g[0][4])+'</small></span>'+track(v.amount,max,tone(v.g))+'<b>'+(measure===8?dur(v.len):fmt(v.n))+'</b></button>').join('')+
  '<div class="bar foot"><small>Bars scaled to the largest match</small><div class="row"><button data-shift="-1" '+(!rankOffset?'disabled':'')+'>Previous</button><button data-shift="1" '+(rankOffset+limit>=rankings.length?'disabled':'')+'>Next</button></div></div>'
  const v=vis.find(x=>x.id===selection)
  if(!v){$('focus').innerHTML='<p>No speakers match these filters.</p>';return}
  let g=v.g
  $('focus').innerHTML='<div class="bar"><h2>'+esc(v.label)+'</h2><span class="pill">'+dur(v.len)+'</span></div><p>'+fmt(v.n)+' recordings · '+esc(uniq(g,4).join(', '))+'</p><div class="bar line"><small>Style</small><small>Duration</small></div><div class="styleList">'+uniq(g,5).map(s=>[s,sum(g.filter(r=>r[5]===s),8)]).sort((a,b)=>b[1]-a[1]).map(([s,n])=>'<div class="bar line">'+esc(s)+'<b>'+dur(n)+'</b></div>'+track(n,v.len,tone(g))).join('')+'</div><a class="sampleGo" href="'+sampleLink(v.id)+'">Listen and view timings →</a><button id="voiceDetails">View '+uniq(g,0).length+' batches</button>'
  $('voiceDetails').onclick=()=>details({cells:[v.label],g})
 }
 draw()
 $('rankSearch').oninput=e=>{query=e.target.value;rankOffset=0;draw()}
 $('ranks').onclick=e=>{
  const b=e.target.closest('button');if(!b)return
  if(b.dataset.rank){selection=rankings[+b.dataset.rank].id;if(e.target.closest('.voiceName'))return location.assign(sampleLink(selection))}
  if(b.dataset.shift&&isFinite(limit))rankOffset+=limit*Number(b.dataset.shift)
  draw()
 }
}
document.addEventListener('click',e=>{
 const b=e.target.closest('button');if(!b)return
 if(b.dataset.measure){measure=Number(b.dataset.measure);rankOffset=0;render()}
 if(b.dataset.band){band=band===Number(b.dataset.band)?-1:Number(b.dataset.band);rankOffset=0;render()}
})
async function batch(n){
 const files=db.storage[n]||{}
 const featureList=['transcripts','annotations','mimi-8','encodec-12k']
 show(n,featureList.map(k=>'<div class="bar line"><span>'+esc(k)+'</span><b>'+(files[k]?(files[k]/1048576).toFixed(2)+' MB':'Pending')+'</b></div>').join('')+'<p>Training downloads can omit the recordings.</p><div id="sampleBox">'+(files.samples?'Loading sample transcripts…':'Sample recordings pending')+'</div>')
 if(!files.samples)return
 const box=$('sampleBox'),base='/api/sample/'+encodeURIComponent(n)+'/'
 try{
  const r=await fetch(base+'index.json')
  if(!r.ok)throw Error()
  const samples=await r.json()
  box.innerHTML=samples.map(s=>'<p><b>'+s.number+' · '+esc(s.speaker)+'</b></p><p lang="hi">'+esc(s.text)+'</p><audio controls preload="none" src="'+base+String(s.number).padStart(2,'0')+'.wav"></audio>').join('')
 }catch{box.textContent='Samples are temporarily unavailable.'}
}

let runQuery='',runOffset=0
const rate=n=>n==null?'—':Number(n.toPrecision(4)).toString()
const metric=n=>n==null?'—':Number(n).toFixed(4)
function state(r){
 const live=/^(training|active|running|starting|loading|validating|rendering)$/i.test(r.state)
 return live&&now()-r.time>120?'Stale':r.state
}
function training(){
 updateTraining()
 if($('runQuery'))return drawRuns()
 $('content').innerHTML='<section class="table"><div class="bar heading"><div><h2>Execution history</h2><small>Monitor, ledger and experiment records can overlap. Times shown in IST.</small></div><input type="search" id="runQuery" placeholder="Find an experiment…" value="'+esc(runQuery)+'"></div><div id="execution"></div></section>'
 $('runQuery').oninput=e=>{runQuery=e.target.value;runOffset=0;drawRuns()}
 drawRuns()
}
function drawRuns(){
 const rs=db.runs.filter(r=>[r.title,r.source,state(r)].join(' ').toLowerCase().includes(runQuery.toLowerCase()))
 if(runOffset>=rs.length)runOffset=0
 $('execution').innerHTML='<div class="tabular"><table><thead><tr><th>Experiment</th><th>Status</th><th>Update</th><th>Learning rate</th><th>Loss</th><th>Validation</th><th>Last record</th></tr></thead><tbody>'+rs.slice(runOffset,runOffset+limit).map(r=>'<tr data-run="'+r.id+'"><td><b>'+esc(r.title)+'</b><br><small>'+esc(r.source)+'</small></td><td>'+esc(state(r))+'</td><td>'+(r.step==null?'—':fmt(r.step))+'</td><td>'+rate(r.lr)+'<br><small>'+r.rateType+'</small></td><td>'+metric(r.loss)+'</td><td>'+metric(r.validation)+'</td><td>'+clock(r.time)+'</td></tr>').join('')+'</tbody></table></div><div class="bar foot">'+pageSize('History')+'<small>'+rs.length+' records · Select a row for metrics</small><div class="row"><button data-jump="-1" '+(runOffset===0?'disabled':'')+'>Previous</button><button data-jump="1" '+(runOffset+limit>=rs.length?'disabled':'')+'>Next</button></div></div>'
}
function sparkline(pts,index,title,color){
 const xy=pts.filter(a=>a[index]!=null).map(a=>[a[0],a[index]])
 if(!xy.length)return ''
 const low=Math.min(...xy.map(x=>x[1])),high=Math.max(...xy.map(x=>x[1])),max=Math.max(...xy.map(x=>x[0]),1)
 const path=xy.map(([x,y])=>[6+588*x/max,100-90*(y-low)/(high-low||1)])
 return '<div class="bar line"><b>'+title+'</b><small>'+rate(low)+' – '+rate(high)+'</small></div>'+(path.length===1?'<small>Single reading</small>':'<svg viewBox="0 0 600 112" role="img" aria-label="'+title+' by step"><path d="M6 10H594 M6 55H594 M6 100H594" stroke="#30302e"/><polyline stroke="'+color+'" fill="none" points="'+path.join(' ')+'" stroke-width="2"/></svg>')
}
document.addEventListener('click',async e=>{
 let b=e.target.closest('[data-run],[data-jump]');if(!b)return
 if(b.dataset.jump){runOffset+=Number(b.dataset.jump)*limit;drawRuns();return}
 const r=db.runs.find(v=>v.id===b.dataset.run)
 show(r.title,'<p>'+esc(r.source)+' · '+esc(state(r))+' · '+clock(r.time)+'</p><p>Learning rate '+rate(r.lr)+' · '+r.rateType+' · Batch size '+(r.batch??'—')+' · Training clips '+(r.clips??'—')+'</p><div id="runChart">Reading metrics…</div>')
 const box=$('runChart')
 try{
  const res=await fetch('/api/run/'+r.id);if(!res.ok)throw Error()
  const pts=await res.json()
  box.innerHTML=sparkline(pts,2,'Training loss',colors[0])+sparkline(pts,3,'Validation loss',colors[1])+sparkline(pts,1,'Recorded learning rate',colors[2])+'<p>Latest readings</p><div class="tabular"><table><tr><th>Step</th><th>Learning rate</th><th>Loss</th><th>Validation</th></tr>'+pts.slice(-15).reverse().map(a=>'<tr><td>'+a[0]+'</td><td>'+rate(a[1])+'</td><td>'+metric(a[2])+'</td><td>'+metric(a[3])+'</td></tr>').join('')+'</table></div>'
 }catch{box.textContent='Could not retrieve measurements.'}
})
function eligibility(rows){
 const report=db.jobs.quality,index=new Map(),reasons={},bySource={},speakers=new Set()
 for(const [batch,speaker,style,split,reason,n,c] of report?.rows||[]){
  const k=JSON.stringify([batch,speaker,style,split])
  if(!index.has(k))index.set(k,[])
  index.get(k).push([reason,n,c])
 }
 let eligible=0,excluded=0,clips=0
 const hold=(why,n)=>{reasons[why]=(reasons[why]||0)+n;excluded+=n}
 for(const r of rows){
  r[10]=0
  if(r[6]!=='train'){hold('held_out',r[8]);continue}
  if(!r[3]){hold('unassigned',r[8]);continue}
  const v=index.get(JSON.stringify([r[0],r[3],r[5],r[6]]))
  if(!v)continue
  for(const [why,n,c] of v){
   if(why!=='pass'){hold(why,n);continue}
   eligible+=n;clips+=c;r[10]+=n;speakers.add(r[3]);bySource[r[1]]=(bySource[r[1]]||0)+n
  }
 }
 return {eligible,excluded,clips,speakers:speakers.size,bySource,reasons,pending:sum(rows,8)-eligible-excluded}
}
function transcriptBreakdown(report){
 const b=report?.cohorts
 if(!b?.initial)return ''
 const row=(label,[count,total,num,accepted,pending,remaining])=>'<tr><td>'+label+'</td><td>'+hours(total).toFixed(2)+' h</td><td>'+fmt(num)+'</td><td>'+hours(accepted).toFixed(2)+' h</td><td>'+hours(remaining).toFixed(2)+' h</td><td>'+hours(total-accepted-remaining).toFixed(2)+' h</td></tr>'
 return '<details id="cohortReport"><summary>Transcript approvals across all batches · '+hours(b.initial[3]).toFixed(2)+' of the original '+hours(b.initial[1]).toFixed(2)+' h recovered</summary><div class="tabular"><table><thead><tr><th>Original flag</th><th>Flagged</th><th>Added clips</th><th>Added hours</th><th>Awaiting batch</th><th>Still held</th></tr></thead><tbody>'+row('Transcript only',b.transcript)+row('Transcript and boundary',b.both)+row('First 12 batches · transcript only',b.initial)+'</tbody></table></div><small>The last row is a subset of the first. Still held includes other audio checks and listening exclusions.</small></details>'
}
function eligiblePanel(rows,q=eligibility(rows)){
 const report=db.jobs.quality,{eligible,excluded,pending,reasons}=q
 const stat=(label,n,color)=>'<div><small><i class="dot" style="background:'+color+'"></i>'+label+'</small><div class="qcValue">'+hours(n).toFixed(2)+' h</div></div>'
 const labels={speaker_excluded:'Speaker excluded from training',listener_review:'Boundary change declined during listening review',held_out:'Validation and other held-out splits',unassigned:'No speaker ID',prior_review:'Existing quality or transcript flags',level:'Outside the loudness target',noise_review:'Possible background noise or insufficient quiet audio',features:'Missing or invalid training features',duplicate:'Duplicate or held-out match'}
 return '<section class="qc"><div class="bar"><div><h2>Training eligible</h2><b id="eligibleHours">'+(report?.prior_restored?hours(eligible).toFixed(2)+' h':'Checking…')+'</b></div>'+stat('Pending checks',pending,'#cca4ff')+stat('Excluded or held out',excluded,'#ffda44')+'</div><div class="dist">'+[eligible,pending,excluded].map((n,i)=>n?'<i style="flex:'+n+';background:'+['#e5cdfb','#cca4ff','#ffda44'][i]+'"></i>':'').join('')+'</div><div class="bar"><small>'+(report?'Updated '+clock(report.at)+' IST · ':'')+'SYSPIN and Studio use prior approvals. Transcript-only approvals reuse supplied text and existing audio checks.</small></div><div class="bar"><small>'+(report?.energy_batches?'Boundary updates across all data · '+report.energy_batches+' / 19 batches · '+fmt(report.energy_clips)+' recovered clips · '+hours(report.energy_samples).toFixed(2)+' h included':'Boundary checks in progress')+'</small><button id="explain" class="clear">View exclusions</button></div><div class="bar"><small id="transcriptProgress">Supplied transcripts · '+(report?.cohorts?.transcript?.[4]===0?'Transcript-only complete · ':'')+'Combined checks '+(report?.supplied_batches||0)+' / 19 batches · '+fmt(report?.supplied_clips||0)+' additional clips · '+hours(report?.supplied_samples||0).toFixed(2)+' h included · '+fmt(report?.combined||0)+' also needed timing corrections</small><a href="http://127.0.0.1:8848/transcripts-2" target="_blank" rel="noopener">Review transcripts ↗</a></div>'+transcriptBreakdown(report)+'</section>'
}
document.addEventListener('click',e=>{
 if(e.target.id!=='explain')return
 const q=eligibility(db.groups.filter(r=>Object.entries(filters).every(([k,v])=>!v||r[k]===v)))
 const labels={speaker_excluded:'Speaker excluded from training',listener_review:'Boundary change declined during listening review',held_out:'Validation and other held-out splits',unassigned:'No speaker ID',prior_review:'Existing quality or transcript flags',level:'Outside the loudness target',noise_review:'Possible background noise or insufficient quiet audio',features:'Missing or invalid training features',duplicate:'Duplicate or held-out match'}
 show('Excluded or held out · '+hours(q.excluded).toFixed(2)+' h','<p>Each recording is counted once. Pending checks are separate.</p>'+Object.entries(q.reasons).sort((a,b)=>b[1]-a[1]).map(([k,n])=>'<div class="bar line">'+esc(labels[k]||k)+'<b>'+hours(n).toFixed(2)+' h</b></div>').join(''))
})


window.addEventListener('hashchange',()=>{
 if(location.hash==='#training'&&page!=='Training'&&db){page='Training';init()}
})

let runChoice='',runRequest=0
$('runs').onchange=e=>{runChoice=e.target.value;updateTraining()}
function metrics(id,rows){$(id).innerHTML=rows.filter(([name])=>!/^Level [0-9]+/i.test(name)).map(([name,value])=>`<div class="metric" data-name="${esc(name)}">${esc(name)}<b>${esc(value)}</b></div>`).join('')}
// Live readings are keyed by run and metric, since a snapshot rebuilds the cards.
const lowMotion=matchMedia('(prefers-reduced-motion: reduce)');
const counterCache=new Map();
let counterRun='',counterFrame=0;
const numberToken=/-?\d+(?:[.,\u00a0\u202f]\d+)*(?:e[+-]?\d+)?/gi;
const decimalMark=new Intl.NumberFormat().formatToParts(1.5).find(p=>p.type==='decimal')?.value||'.';
function asReading(token){
 if(/[eE]/.test(token))return Number(token);
 return Number(token.split(decimalMark).map(s=>s.replace(/[.,\u00a0\u202f]/g,'')).join('.'));
}
function rollingNumber(from,to){
 const start=asReading(from),end=asReading(to);
 if(!Number.isFinite(start)||!Number.isFinite(end)||start===end)return;
 const scientific=/e/i.test(to);
 const digits=scientific?to.split(/e/i)[0].split('.')[1]?.length||0:to.split(decimalMark)[1]?.length||0;
 const format=scientific?null:new Intl.NumberFormat(undefined,{maximumFractionDigits:Math.min(12,digits)});
 return fraction=>{
  const value=start+(end-start)*fraction;
  return scientific?value.toExponential(digits):format.format(value);
 };
}
// The sign describes movement. A fall in error is an improvement.
function readingChange(name,from,to){
 if(!from||from===to||from.replace(numberToken,'#')!==to.replace(numberToken,'#'))return;
 let better;
 if(/^(?:Round train loss|Training loss|Validation loss|Audio loss|Held-out loss|New-speaker loss|(?:Streaming )?(?:CER|WER)|Character error rate|Word error rate|Duplicate outputs|Length-cap hits)$/.test(name))better=-1;
 else if(/^(?:Clips \/ sec(?: · training)?|Accuracy|Natural EOS|Exact transcripts)$/.test(name))better=1;
 else if(/^(?:Updates|Generated|Scored|Round|Checkpoint)$/.test(name))better=1;
 else if(/^(?:CPU utilization|GPU utilization|GPU memory|VRAM|LR|Learning rate|Peak allocated)$/.test(name))better=0;
 else return;
 const old=from.match(numberToken)?.[0],value=to.match(numberToken)?.[0];
 if(!old||!value)return;
 const direction=Math.sign(asReading(value)-asReading(old));
 if(!direction||direction<0&&/^(?:Updates|Generated|Scored|Round|Checkpoint)$/.test(name))return;
 return {sign:direction>0?'+':'−',tone:!better?'neutral':direction===better?'good':'bad',old,value};
}
const flashDuration=3000;
function showChange(node,reading,now){
 const elapsed=now-reading.start;
 if(!reading.change||elapsed>=flashDuration)return;
 const {sign,tone,old,value}=reading.change;
 const flag=document.createElement('span');
 flag.className='change-flag';
 flag.dataset.sign=sign;flag.dataset.tone=tone;
 flag.title=(sign==='+'?'Increased':'Decreased')+' from '+old+' to '+value+(tone==='neutral'?'':tone==='good'?' · Favorable':' · Unfavorable');
 flag.setAttribute('role','img');flag.setAttribute('aria-label',flag.title);
 // A refresh can rebuild this node. Continue the original flash instead of replaying it.
 flag.style.animationDelay=-elapsed+'ms';
 node.append(flag);
 setTimeout(()=>flag.remove(),flashDuration-elapsed);
}
function pulseCard(card,tone,elapsed){
 if(!card||elapsed>=flashDuration)return;
 const pulse=document.createElement('span');
 pulse.className='card-pulse';
 pulse.setAttribute('aria-hidden','true');
 pulse.dataset.tone=tone;
 pulse.style.animationDelay=-elapsed+'ms';
 card.append(pulse);
 setTimeout(()=>pulse.remove(),flashDuration-elapsed);
}
function animateReadings(run,feed){
 const identity=JSON.stringify([run?.id,feed?.job,feed?.trial]);
 if(identity!==counterRun){counterRun=identity;counterCache.clear()}
 cancelAnimationFrame(counterFrame);
 const now=performance.now(),frames=[],changes=[],pulses=new Map();
 document.querySelectorAll('.stat>.card-pulse').forEach(pulse=>pulse.remove());
 const live=!document.hidden&&!run?.historical;
 const enabled=live&&!lowMotion.matches;
 const summaryNames=(run?.depth||['try18','try19','try19r','try19f'].includes(run?.id))?{duration:'Updates',gate:'Round',round:'Pilot progress',backup:'Checkpoint'}:run?.id==='e9'?{gate:feed?.dynamic?'Clips':'CER','panel-wer':'WER',duration:'Updates',round:'Round',backup:'Checkpoint'}:{};
 const nodes=document.querySelectorAll('.metrics[id] .metric[data-name] b,.summary .stat [id]:not(#progress),#e8-step,#e8-backups,#evalbadge,#best,#e5-current,.gpu-avg');
 for(const node of nodes){
  if(node.closest('[hidden],dialog:not([open])')||node.textContent.includes(':')||node.querySelector('#panel-wer'))continue;
  const key=node.id||node.closest('.metrics').id+'/'+(node.closest('.metric').dataset.name)+(node.matches('.gpu-avg')?'/avg':'');
  const text=node.textContent,previous=counterCache.get(key);
  const next=previous?.text===text?previous:{text,start:now,from:previous?.text};
  if(live&&next!==previous){
   const name=summaryNames[node.id]||node.closest('.metric')?.dataset.name;
   if(name&&!node.matches('.gpu-avg'))next.change=readingChange(name==='Total CER'?'CER':name,next.from,text);
  }
  if(live&&next.change&&now-next.start<flashDuration){
   changes.push([node,next]);
   const card=node.closest('.metric,.stat'),prior=pulses.get(card);
   // Opposing changes on one card (e.g. CER and WER) get a single amber highlight.
   const tone=prior&&prior.tone!==next.change.tone?'neutral':next.change.tone;
   pulses.set(card,{tone,start:Math.max(prior?.start??0,next.start)});
  }
  counterCache.set(key,next);
  // Never count up from an invented zero or blend two different readings.
  if(!enabled||!next.from||now-next.start>=460||next.from.replace(numberToken,'#')!==text.replace(numberToken,'#'))continue;
  if(key==='roundcount'&&asReading(next.from.match(numberToken)?.[0]||'0')>asReading(text.match(numberToken)?.[0]||'0'))continue;
  if(key==='e8-step'&&next.from.match(/Round [0-9]+/)?.[0]!==text.match(/Round [0-9]+/)?.[0])continue;
  const old=next.from.match(numberToken)||[],pieces=[];
  let index=0,pointer=0;
  for(const match of text.matchAll(numberToken)){
   const token=match[0],from=old[index++];
   if(!from||from===token)continue;
   const interpolate=rollingNumber(from,token);
   if(!interpolate)continue;
   // The DOM always holds the final measurement, even while the digits roll.
   const span=document.createElement('span');
   span.className='counting';span.append(document.createElement('span'));span.firstChild.textContent=token;
   pieces.push(text.slice(pointer,match.index),span);
   pointer=match.index+token.length;
   frames.push({span,interpolate,start:next.start});
  }
  if(pieces.length)node.replaceChildren(...pieces,text.slice(pointer));
 }
 for(const [node,reading] of changes)showChange(node,reading,now);
 for(const [card,{tone,start}] of pulses)pulseCard(card,tone,now-start);
 function tick(time){
  let active=false;
  for(const {span,interpolate,start} of frames){
   if(!span.isConnected)continue;
   const t=Math.max(0,(time-start)/460);
   if(t>=1||lowMotion.matches||document.hidden){span.replaceWith(span.textContent);continue}
   span.dataset.frame=interpolate(1-(1-t)**3);active=true;
  }
  if(active)counterFrame=requestAnimationFrame(tick);
 }
 if(frames.length)tick(now);
}

function signalFor(status,delayed=false){
 if(/\b(failed|failure|error|off|stopped|terminated|exited|cancelled|canceled|shutdown)\b/i.test(status))return 'stopped';
 if(/\b(finished|completed?|verified|archived)\b/i.test(status))return 'complete';
 if(delayed||/paus|review|wait|idle|block|delay|stale|loading|starting|queued|setup|connecting|pending|stopping/i.test(status))return 'waiting';
 return /\b(running|training|generating|scoring|validation|validating|processing|active)\b/i.test(status)?'running':'unknown';
}
function drawGpuHistory(feed){
 const card=$('e5-gpu').querySelector('[data-name="GPU utilization"]');
 if(!card||!feed?.hardware?.length)return;
 // Sample order preserves multiple readings taken at the same training update.
 const readings=feed.hardware.slice(-48).map(row=>Array.isArray(row)?row[1]:row?.metrics?.gpu_pct);
 const valid=v=>Number.isFinite(v)&&v>=0&&v<=100;
 const values=readings.filter(valid);
 if(values.length<2)return;
 const average=fmt(values.reduce((sum,v)=>sum+v,0)/values.length,1);
 const summary=`GPU utilization · last ${values.length} readings · average ${average}% · min ${fmt(Math.min(...values))}% · peak ${fmt(Math.max(...values))}%`;
 let line='',area='',first=null,last=null;
 for(let i=0;i<readings.length;i++){
  const v=readings[i];
  if(!valid(v))continue;
  const x=+(3+94*i/(readings.length-1)).toFixed(2),y=+(27-.24*v).toFixed(2);
  const point=`${first===null?'M':'L'}${x},${y} `;
  line+=point;area+=point;
  first??=x;last=[x,y];
  if(!valid(readings[i+1])){area+=`L${x},29 L${first},29 Z `;first=null}
 }
 card.classList.add('gpu-history');card.title=summary;
 card.firstChild.replaceWith(Object.assign(document.createElement('span'),{className:'gpu-label',textContent:'GPU utilization'}));
 card.insertAdjacentHTML('beforeend',`<span class="gpu-plot">
  <svg viewBox="0 0 100 30" preserveAspectRatio="xMidYMid meet" role="img" aria-label="${esc(summary)}">
   <defs><linearGradient id="gpu-fill" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#7625c4" stop-opacity=".5"/><stop offset="1" stop-color="#9345cf" stop-opacity=".04"/></linearGradient></defs>
   <path d="${area}" fill="url(#gpu-fill)"/>
   <path d="${line}" fill="none" stroke="#6f22ab" stroke-width="1.65" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>
   <circle cx="${last[0]}" cy="${last[1]}" r="2.8" fill="#52158d" stroke="#faf0ff" stroke-width="1.1"/>
  </svg></span><span class="gpu-avg">Avg ${average}%</span>`);
}
function chart(id,legend,points,series,bestKey,byRound=false){
 const dashed=(key,i)=>i===1||key==='val_a_loss';
 $(legend).innerHTML=series.map(([key,name],i)=>`<span><i style="border-color:${colors[i]};border-top-style:${dashed(key,i)?'dashed':'solid'}"></i>${esc(name)}</span>`).join('');
 const values=points.flatMap(p=>series.map(([k])=>p.metrics[k]).filter(v=>typeof v==='number'));
 if(!values.length){$(id).innerHTML='<div class="empty">No measurements yet<small>Values appear when the worker reports them</small></div>';return}
 const w=620,h=170,left=45,right=12,top=13,bottom=25,lo=Math.min(...values),hi=Math.max(...values),pad=Math.max((hi-lo)*.12,Math.abs(hi)*.02,1e-8),min=lo>=0?Math.max(0,lo-pad):lo-pad,max=hi+pad;
 const xmin=Math.min(...points.map(p=>p.step)),xmax=Math.max(...points.map(p=>p.step));
 const x=v=>left+(v-xmin)/(xmax-xmin||1)*(w-left-right), y=v=>top+(max-v)/(max-min)*(h-top-bottom);
 let svg=`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(series.map(s=>s[1]).join(', '))} by ${byRound?"round":"training update"}">`;
 for(let i=0;i<4;i++){let v=min+(max-min)*i/3;svg+=`<line x1="${left}" x2="${w-right}" y1="${y(v)}" y2="${y(v)}" stroke="#e9eef4"/><text x="${left-6}" y="${y(v)+3}" text-anchor="end" font-size="9" fill="#7c8a9b">${Math.abs(v)<.001?v.toExponential(1):fmt(v,hi-lo<.5?3:1)}</text>`}
 series.forEach(([key,name],i)=>{
  const samples=points.filter(p=>typeof p.metrics[key]==='number');
  if(!samples.length)return;
  const path=samples.map((p,n)=>`${n?'L':'M'}${x(p.step)},${y(p.metrics[key])}`).join(' ');
  if(!i&&samples.length>1){
   svg+=`<defs><linearGradient id="${id}-area" x1="0" x2="0" y1="0" y2="1"><stop stop-color="${colors[i]}" stop-opacity=".33"/><stop offset="1" stop-color="${colors[i]}" stop-opacity=".035"/></linearGradient></defs>
    <path d="${path} L${x(samples.at(-1).step)},${h-bottom} L${x(samples[0].step)},${h-bottom} Z" fill="url(#${id}-area)"/>`;
  }
  svg+=`<path d="${path}" fill="none" stroke="${colors[i]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" ${dashed(key,i)?'stroke-dasharray="4 6"':''}/>`;
  samples.forEach((p,n)=>{
   const radius=n===samples.length-1?3.2:samples.length>40?1.35:2.5;
   svg+=`<circle cx="${x(p.step)}" cy="${y(p.metrics[key])}" r="${radius}" fill="${colors[i]}"><title>${esc(name)} · ${byRound?"":"· update "+p.step} · ${fmt(p.metrics[key],5)}</title></circle>`;
  });
 });
 if(bestKey==='val_a_loss'){
  for(const {previous,p,rises,color} of validationTrend(points).marked){
   const a=x(previous.step), b=y(previous.metrics.val_a_loss), c=x(p.step), d=y(p.metrics.val_a_loss);
   svg+=`<g data-rises="${rises}"><title>Round ${p.metrics.round} · validation ${fmt(p.metrics.val_a_loss,5)} · ${rises} consecutive rises</title><path d="M${a},${b} L${c},${d}" stroke="${color}" stroke-width="3.5"/><circle cx="${c}" cy="${d}" r="4" fill="${color}"/></g>`;
  }
 }
 if(bestKey){const ps=points.filter(p=>p.metrics[bestKey]!=null),best=ps.reduce((b,p)=>!b||p.metrics[bestKey]<b.metrics[bestKey]?p:b,null);if(best)svg+=`<line x1="${x(best.step)}" x2="${x(best.step)}" y1="8" y2="${h-bottom}" stroke="#94a3b8" stroke-dasharray="3 3"><title>Best validation · round ${fmt(best.metrics.round)}</title></line>`}
 if(bestKey&&state?.rules&&bestKey!=='val_a_loss'){const measured=points.map(p=>p.metrics[bestKey]).filter(v=>typeof v==='number');if(measured.length){const threshold=Math.min(...measured)*(1+state.rules.validation_rise_pct/100);if(threshold>=min&&threshold<=max)svg+=`<line x1="${left}" x2="${w-right}" y1="${y(threshold)}" y2="${y(threshold)}" stroke="#b87508" stroke-dasharray="5 4"><title>Review threshold: ${state.rules.validation_rise_pct}% above best; warning after ${state.rules.validation_patience} checks. Not a universal danger level.</title></line>`}}
 if(byRound){
  const ticks=new Set(Array.from({length:Math.min(7,xmax-xmin+1)},(_,i)=>Math.round(xmin+i*(xmax-xmin)/Math.max(1,Math.min(6,xmax-xmin)))));
  for(const n of ticks)svg+='<text x="'+x(n)+'" y="'+(h-6)+'" text-anchor="'+(n===xmin?'start':n===xmax?'end':'middle')+'" font-size="10" fill="#586778">R'+n+'</text>';
  $(id).innerHTML=svg+'</svg>';return
 }
 svg+=`<text x="${left}" y="${h-6}" font-size="9" fill="#7c8a9b">${xmin}</text><text x="${w-right}" y="${h-6}" text-anchor="end" font-size="9" fill="#7c8a9b">${xmax} updates</text></svg>`;$(id).innerHTML=svg;
}

function graph(key,title,subtitle,label){
 return '<section><div class="bar"><h2>'+esc(title)+'</h2><span class="badge">'+esc(label)+'</span></div><small>'+esc(subtitle)+'</small><div id="'+key+'Legend" class="legend"></div><div id="'+key+'Graph" class="chart"></div><div class="metrics" id="'+key+'Metrics"></div></section>'
}
async function updateTraining(){
 if(page!=='Training')return
 const seq=++runRequest,rs=db.runs||[],sel=$('runs')
 const r=rs.find(x=>x.id===runChoice)||rs.find(x=>/^(training|active|running)$/i.test(state(x)))||rs[0]
 if(!r){$('lastUpdateAt').textContent='No recorded runs';return}
 const opts=rs.map(x=>'<option value="'+esc(x.id)+'">'+esc(x.title)+' · '+esc(x.source)+'</option>').join('')
 if(sel.innerHTML!==opts)sel.innerHTML=opts
 sel.value=r.id
 const prosodyRun=r.id==='syspin-mimi8-prosody',largeRun=r.id==='syspin-mimi8-large',pauseRun=prosodyRun||largeRun||r.id==='syspin-mimi8-pause',scheduled=pauseRun||r.id==='syspin-mimi8-scheduled',full=scheduled||r.id==='syspin-mimi8-full',repeat=r.id==='syspin-dac8-rerun',dac=repeat||r.id==='syspin-dac8',sys=dac||r.id.startsWith('syspin-mimi8'),text=r.title==='Causal Mimi 32 · Text to codes'
 const get=async path=>{const res=await fetch(path,{cache:'no-store'});if(!res.ok)throw Error();return res.json()}
 try{
  const [pts,d]=await Promise.all([get('/api/run/'+r.id),sys?get(prosodyRun?'/api/syspin-prosody-training':largeRun?'/api/syspin-large-training':pauseRun?'/api/syspin-pause-training':scheduled?'/api/syspin-scheduled-training':full?'/api/syspin-full-training':repeat?'/api/syspin-retry-training':dac?'/api/syspin-dac-training':r.id.endsWith('-depth')?'/api/syspin-depth-training':r.id.endsWith('-nohistory')?'/api/syspin-nohistory-training':'/api/syspin-training'):text?get('/api/m32-training').catch(()=>null):null])
  if(seq!==runRequest||page!=='Training')return
  const a=d?.text,step=a?.step??r.step,total=a?.total??r.target,ts=a?.heartbeat??r.time
  const status=state({...r,state:a?.phase??r.state,time:ts}),active=/^(training|active|running)$/i.test(status)
  $('runstate').textContent=status;$('runstate').dataset.signal=signalFor(status)
  $('lastUpdateAt').textContent='Updated '+clock(ts)+' IST'
  const percent=total&&step!=null?(step/total*100).toFixed(2)+'%':'—'
  const label=fmt(step)+(total?' / '+fmt(total):'')+' updates'
  const lr=a?.lr??r.lr,loss=a?.loss??r.loss
  const scores=d?.scores||[],current=scores.at(-1),valid=d?.validations||[]
  const cer=x=>sys?'—':Number.isFinite(x)?fmt(100*x,2)+'%':'Pending'
  const chars=scores.reduce((s,v)=>s+v.characters,0),errors=scores.reduce((s,v)=>s+v.errors,0)
  const summary=(id,title,value,desc,tip='')=>'<div class="stat" title="'+esc(tip)+'"><small>'+esc(title)+'</small><strong id="'+id+'">'+esc(value)+'</strong><small>'+esc(desc)+'</small></div>'
  const round=a?.clip_round?fmt(a.clip_round)+' / '+fmt(a.clip_rounds):'—'
  const roundInfo=a?.clip_step?fmt(a.clip_step)+' / '+fmt(a.clip_limit)+' updates this round':'No round breakdown'
  const schedule=d?.evaluation_steps||[]
  const nextStep=schedule.find(i=>i>step)
  const next=nextStep?fmt(nextStep):step>=total?'Final':'Pending'
  $('runSummary').innerHTML='<div id="e5-registry"><div class="bar"><div class="row"><h2>'+esc(r.title)+'</h2><span class="badge device">'+esc(r.source)+'</span></div><small>'+(dac?'Descript DAC · 24 kHz · 8 codebooks':prosodyRun?'Mimi 8 · 1-frame delay · Layer 1 at 0.7 / top 50 · Layers 2–8 at 0.6 / top 250 and greedy':largeRun?'768 wide · 12 temporal layers · 6 × 512 depth · 1-frame delay · Layer 1 gets 50% of code loss':scheduled?'Mimi 8 · One-frame acoustic delay · History corruption '+(a?.history_corruption==null?'up to 15%':fmt(100*a.history_corruption,2)+'%')+' · Layer 1 sampling at 0.7, top 50':sys?'Default Mimi decoder · 8 codebooks':text?'Default Mimi decoder · 32 codebooks':'')+'</small></div>'+
   '<div class="bar"><span id="e8-step">'+esc(status)+' · '+label+'</span><small>'+(a?'Sampler epoch '+fmt(a.epoch)+' · '+fmt(a.round_step)+' / '+fmt(a.round_steps)+' updates':'')+'</small></div>'+
   '<progress id="e8-bar" max="'+(total||1)+'" value="'+(step||0)+'" aria-label="Overall training progress"></progress><div class="metrics" id="e5-gpu"></div></div>'+
   '<div class="summary">'+summary('round','Training progress',percent,label)+summary('clips','Training set',fmt(r.clips),full?fmt(a.unique_hours,2)+' h · 731 held out':dac?'5.00 h · 180 held out':sys?'39.59 h · 180 held out':text?'162.70 h · 731 held out':'Clips')+
   summary('gate','Round',round,roundInfo,full?'1 round = 74,918 clips · 4,683 updates':dac?'1 round = 2,432 clips · 304 updates':sys?'1 round = 19,150 clips · 1,197 updates':'1 round = 74,918 clip selections, including repeats. The final round is partial.')+
   summary('duration','Optimizer updates',fmt(step),a?fmt(a.round_clips)+' selections this round':fmt(total)+' planned')+
   summary('backup',text?'Next evaluation':'Validation loss',text?next:metric(r.validation),sys?(d.best?'Best R'+d.best+' · '+metric(d.validations[d.best-1][1]):full?'727 validation clips':'176 validation clips'):text?'16 fixed held-out clips':'Latest measurement')+'</div>'
  const pc=n=>Number.isFinite(n)?fmt(n,1)+'%':'—'
  metrics('e5-gpu',[['CPU utilization',active?pc(d?.cpu):'—'],['Batch size',fmt(a?.batch??r.batch)],['Audio / batch',a?.batch_duration?fmt(a.batch_duration,1)+' s':'—'],['Learning rate',lr==null?'—':lr.toExponential(2)],['GPU utilization',active&&d?.gpu?pc(Number(d.gpu)):'—'],['Audio seen',a?fmt(a.hours,2)+' h':'—'],['Unique audio',a?.unique_hours?fmt(a.unique_hours,2)+' h':'—']])
  if(d&&active)drawGpuHistory({hardware:(d.hardware||[]).map(x=>[x[0],x[2]])})
  const history=new Map(pts.map(([step,lr,train_loss,validation])=>[step,{step,metrics:{lr,train_loss,validation}}]))
  if(a&&!sys)history.set(step,{step,metrics:{lr,train_loss:loss}})
  for(const [i,v] of valid){if(!history.has(i))history.set(i,{step:i,metrics:{}});history.get(i).metrics.validation=v}
  const points=[...history.values()].sort((a,b)=>a.step-b.step)
  const validation=valid.at(-1)?.[1]??points.filter(x=>x.metrics.validation!=null).at(-1)?.metrics.validation??r.validation
  if(!$('trainingCharts'))$('plotDeck').innerHTML='<div id="trainingCharts" style="display:contents"></div><section id="checkpointAudio"></section>'
  $('trainingCharts').innerHTML=graph('loss','01 · Training loss',full?(valid.length?'Code loss · 727 fixed clips per split · Lower is better':'Recent training batches · Validation after round 1'):sys?'Code loss · 176 fixed clips per split · Lower is better':r.source+' · Loss by update',label)+
   (pauseRun?graph('speech','02 · Pauses & duration','727 validation clips · Pauses of 80 ms or longer · 100% duration matches the recorded total',a.timing?.length?'Round '+a.timing.at(-1).round:'After round 1'):graph('speech','02 · Character error rate',sys?'ASR scoring unavailable for this run':text?'16 held-out clips per evaluation · Default Mimi':'Recorded evaluations',sys?'Unscored':current?'Update '+fmt(current.step):'Waiting for evaluation'))+
   graph('optim','03 · Optimization & hardware','Learning rate by update',r.rateType)
  renderCheckpointAudio(r.id,(sys||text)?d?.panels:[],prosodyRun?'First four prompts at round 2 · Recorded timing · Sampled and greedy acoustic codes':largeRun?'Four clips with recorded timing at rounds 2, 4, 6, 8 and 10':full?'Four listening clips at rounds 2, 5 and 10':sys?'Preparing 4 listening clips':text?(step>=schedule[0]?'Preparing 16 listening clips':'First listening samples at '+next+' updates'):'No checkpoint audio attached',pauseRun?a?.comparison:null)
  showAcoustics(largeRun?d?.panels:null)
  if(prosodyRun){
   const info=document.createElement('small')
   info.textContent='EMA 0.999 · Dropout 0.2 · Weight decay 0.05 · 40 warm-up steps · Cosine to 0.00001 · Validation uses predicted pitch and energy'+(d.early?' · Stopped early':'')
   $('runSummary').append(info)
  }
  chart('lossGraph','lossLegend',points,[['train_loss','Training loss'],['validation','Validation loss']])
  metrics('lossMetrics',[['Training loss',metric(loss)],['Validation loss',validation==null?'Pending':metric(validation)],sys?['Recent batch loss',metric(d.batchLoss)]:['Gradient norm',metric(a?.grad)],...((a?.prosody||[]).map((v,i)=>[['Duration','Pause','Pitch','Energy'][i],fmt(v,3)]))])
  if(pauseRun){
   const timing=a.timing||[],last=timing.at(-1)
   const curve=timing.map(v=>({step:v.round,metrics:{round:v.round,precision:100*v.precision,recall:100*v.recall,duration:100*v.duration_ratio}}))
   chart('speechGraph','speechLegend',curve,[['precision','Pause precision %'],['recall','Pause recall %'],['duration','Duration %']],null,true)
   metrics('speechMetrics',last?[
    ['Pauses found',fmt(last.hits)+' / '+fmt(last.reference)],['Predicted pauses',fmt(last.predicted)],['Pause precision',pc(last.precision*100)],['Pause recall',pc(last.recall*100)],
    ['Duration vs recording',pc(last.duration_ratio*100)],['Mean gap error',fmt(last.mae_ms,1)+' ms'],['Predicted gaps',fmt(last.pred_gap_sec,1)+' s'],['Recorded gaps',fmt(last.gap_sec,1)+' s']
   ]:[['Timing evaluation','Pending'],['First audio','Round 2']])
  }else{
  let err=0,n=0
  const curve=scores.map(x=>{err+=x.errors;n+=x.characters;return {step:x.step,metrics:{cer:100*x.cer,total:100*err/n}}})
  chart('speechGraph','speechLegend',curve,[['cer','Current CER'],['total','Total CER']])
  metrics('speechMetrics',[['CER',cer(current?.cer)],['Total CER',cer(chars?errors/chars:null)],['Clips scored',fmt(scores.reduce((v,x)=>v+x.count,0))],['Speakers scored',current?.speakers??'—'],['Voices processed',fmt(a?.speakers)],['Unique clips',fmt(a?.unique)],['Clips incl. repeats',fmt(a?.seen)],['Characters scored',fmt(chars)]])
  $('speechMetrics').querySelector('[data-name="Total CER"]').title='Sum of character errors divided by characters scored across evaluations, including repeat prompts.'
  }
  chart('optimGraph','optimLegend',points,[['lr','Learning rate']])
  metrics('optimMetrics',[['Batch size',fmt(a?.batch??r.batch)],['Peak allocated',a?.peak?fmt(a.peak)+' GB':'—'],['Seconds / update',a?fmt(a.seconds_per_step):'—'],['Total updates',fmt(step)]])
  metrics('sampleMetrics',[['Evaluations',fmt(sys?valid.length:scores.length)],['Latest evaluation',sys?(valid.length?fmt(valid.at(-1)[0]):'Pending'):current?fmt(current.step):'Pending']])
  if(prosodyRun)metrics('sampleMetrics',[['Best EMA round',d.best?'R'+d.best:'Pending'],['Pitch MSE',metric(a.pitchMSE)],['Energy MSE',metric(a.energyMSE)],['Validation clips','727']])
  animateReadings({id:r.id,historical:!active,depth:true},a)
 }catch(e){if(seq===runRequest){console.error(e);$('lastUpdateAt').textContent='Run data unavailable · Retrying'}}
}

function stopCheckpointAudio(){
 $('acousticCompare')?.stopAudio?.()
 document.querySelectorAll('#checkpointAudio audio').forEach(el=>el.pause())
}

// Keep a single audio element across refreshes. Fetch only the recording selected for playback.
function makeClipStrip(root,clips){
 root.innerHTML='<div class="bar"><h2>04 · Checkpoint audio</h2><span class="badge">'+clips.length+' held-out clips</span></div>'+
  '<div class="clipStrip" tabindex="0" aria-label="Validation recordings"></div>'+
  '<div class="clipScroll"><button aria-label="Previous clip">‹</button><input type="range" min="0" max="1000" value="0" aria-label="Scroll through clips"><button aria-label="Next clip">›</button></div>'+
  '<audio hidden preload="none"></audio><div id="sampleMetrics" class="metrics"></div>'
 const strip=root.querySelector('.clipStrip'),audio=root.querySelector('audio')
 const [prev,next]=root.querySelectorAll('.clipScroll button'),slider=root.querySelector('.clipScroll input')
 for(const clip of clips){
  const card=document.createElement('article')
  card.className='reviewClip'
  card.dataset.clip=clip.id
  const g=db.groups.find(row=>row[3]===clip.speaker)
  card.innerHTML='<div class="clipTitle"><b>Clip '+clip.number+'</b><span></span></div><small></small><p lang="hi"></p><div class="clipVersions"></div>'
  card.querySelector('span').textContent=g?voice(clip.speaker,g):clip.speaker
  card.querySelector('small').textContent=clip.id
  card.querySelector('small').title=clip.id
  card.querySelector('p').textContent=clip.text
  strip.append(card)
 }
 let active=null
 function signal(playing){
  if(!active)return
  active.setAttribute('aria-pressed',String(playing))
  active.setAttribute('aria-label',(playing?'Pause ':'Play ')+active.dataset.label)
 }
 audio.onplay=()=>signal(true)
 audio.onpause=audio.onended=()=>signal(false)
 audio.onerror=()=>{
  signal(false)
  if(active){active.title='Recording unavailable · Tap to retry';active.classList.add('failed')}
 }
 strip.onclick=e=>{
  const button=e.target.closest('button[data-track]')
  if(!button)return
  $('acousticCompare')?.stopAudio?.()
  if(active===button&&!audio.paused){audio.pause();return}
  if(active!==button||audio.error){
   audio.pause();signal(false)
   active=button
   active.classList.remove('failed');active.title=active.dataset.label
   audio.src=active.dataset.track
  }
  audio.play().catch(err=>{if(err.name!=='AbortError')signal(false)})
 }
 function limit(){return Math.max(0,strip.scrollWidth-strip.clientWidth)}
 function sync(){
  const max=limit(),left=strip.scrollLeft
  prev.disabled=left<1;next.disabled=left>=max-1
  slider.disabled=!max;slider.value=max?left/max*1000:0
  const visible=Array.from(strip.children).filter(c=>c.offsetLeft+c.offsetWidth>left+2&&c.offsetLeft<left+strip.clientWidth-2)
  slider.setAttribute('aria-valuetext',visible.map(c=>c.querySelector('b').textContent).join(', '))
 }
 function move(dir){
  const x=strip.scrollLeft
  const cards=Array.from(strip.children)
  const card=dir>0?cards.find(c=>c.offsetLeft>x+2):cards.reverse().find(c=>c.offsetLeft<x-2)
  strip.scrollTo({left:card?.offsetLeft??(dir>0?limit():0),behavior:'smooth'})
 }
 prev.onclick=()=>move(-1);next.onclick=()=>move(1)
 slider.oninput=()=>{strip.scrollLeft=Number(slider.value)/1000*limit()}
 strip.onscroll=sync
 strip.onkeydown=e=>{
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();move(e.key==='ArrowRight'?1:-1)}
 }
 const observer=new ResizeObserver(sync)
 observer.observe(strip)
 root.disconnectStrip=()=>observer.disconnect()
 const search=new URLSearchParams(location.search)
 requestAnimationFrame(()=>{
  if(!strip.isConnected)return
  if(search.has('listen')){
   const n=Number(search.get('clip'))
   if(Number.isInteger(n)&&n>0&&n<=clips.length)strip.scrollLeft=strip.children[n-1].offsetLeft
   root.scrollIntoView({block:'center'})
  }
  sync()
 })
}
function pageClipVersions(root){
 const groups=[...root.querySelectorAll('.clipVersions')]
 const pages=Math.max(1,...groups.map(g=>Math.ceil((g.childElementCount-1)/8)))
 let nav=root.querySelector('.clipRounds')
 if(!nav&&pages===1)return
 if(!nav){
  nav=document.createElement('div')
  nav.className='clipRounds'
  nav.innerHTML='<button aria-label="Newer rounds">‹</button><span aria-live="polite"></span><button aria-label="Older rounds">›</button>'
  root.querySelector('.clipStrip').before(nav)
 }
 const show=page=>{
  const index=Math.max(0,Math.min(page,pages-1))
  nav.dataset.index=index
  nav.firstElementChild.disabled=index===0
  nav.lastElementChild.disabled=index===pages-1
  nav.querySelector('span').textContent='Checkpoint page '+(index+1)+' / '+pages
  for(const group of groups){
   Array.from(group.children).forEach((button,i)=>{
    const hide=i!==0&&Math.floor((i-1)/8)!==index
    if(hide&&button.getAttribute('aria-pressed')==='true')stopCheckpointAudio()
    button.hidden=hide
   })
  }
 }
 nav.hidden=pages===1
 nav.firstElementChild.onclick=()=>show(Number(nav.dataset.index)-1)
 nav.lastElementChild.onclick=()=>show(Number(nav.dataset.index)+1)
 show(Number(nav.dataset.index||0))
}
let prosodyRound='latest',prosodyMethod='sampled'
let samplingView='comparison', loadedComparison=null
function renderCheckpointAudio(run,panels=[],pending,comparison=null){
 const root=$('checkpointAudio'),clips=panels[0]?.clips||[]
 if(comparison&&comparison.ids.some((id,i)=>clips[i]?.id!==id))comparison=null
 if(comparison&&loadedComparison!==comparison.rd){samplingView='comparison';loadedComparison=comparison.rd}
 const showSampling=comparison&&samplingView==='comparison'
 const prosody=run==='syspin-mimi8-prosody'
 const pitchRound=prosody&&panels.find(p=>p.round===2&&p.clips.every(c=>c.pitchTest?.['3']))
 const pitchMode=pitchRound&&prosodyRound==='pitch'
 const drawRounds=prosody?panels.filter(p=>p.clips.length&&p.clips.every(c=>c.pitchDraws?.draw5)):[]
 const drawValue=p=>'draws'+p.round
 const draws=drawRounds.find(p=>prosodyRound===drawValue(p))
 const activeRound=draws||(pitchMode?pitchRound:prosody?(panels.find(p=>String(p.round)===prosodyRound)||panels[0]):null)
 const key=JSON.stringify([run,clips.map(c=>c.id),comparison?.rd,samplingView,prosody?[panels.length,prosodyRound,prosodyMethod,drawRounds.map(p=>p.round),Object.keys(pitchRound?.clips?.[0]?.pitchTest||{})]:null])
 if(root.dataset.audioRun!==key){
  stopCheckpointAudio()
  root.disconnectStrip?.()
  root.dataset.audioRun=key
  if(clips.length){
   makeClipStrip(root,clips)
   if(prosody){
    const r=document.createElement('select'),method=document.createElement('select')
    r.setAttribute('aria-label','Prosody round')
    method.setAttribute('aria-label','Acoustic sampling')
    r.add(new Option('Latest · R'+panels[0].round,'latest'))
    panels.forEach(p=>r.add(new Option(p.pair?'Round '+p.round+' · Original, Default, Melody 5':'Round '+p.round,p.round)))
    method.add(new Option('Layers 2–8 · Sampled 0.6 · Top 250','sampled'))
    method.add(new Option('Layers 2–8 · Greedy','greedy'))
    if(pitchRound){
     r.add(new Option('Pitch test · R2','pitch'))
     const toggle=document.createElement('button')
     toggle.type='button'
     toggle.textContent=pitchMode?'All rounds':'Pitch test · R2'
     toggle.setAttribute('aria-pressed',String(!!pitchMode))
     toggle.onclick=()=>{prosodyRound=pitchMode?'latest':'pitch';updateTraining()}
     root.querySelector('.bar').append(toggle)
     method.hidden=!!(pitchMode||draws||activeRound?.pair)
     for(const p of drawRounds){
      const title='5 melodies · R'+p.round
      const value=drawValue(p)
      r.add(new Option(title,value))
      const b=document.createElement('button')
      b.type='button'
      b.textContent=draws===p?'All rounds':title
      b.setAttribute('aria-pressed',String(draws===p))
      b.onclick=()=>{prosodyRound=draws===p?'latest':value;updateTraining()}
      root.querySelector('.bar').append(b)
     }
    }
    r.value=prosodyRound;method.value=prosodyMethod
    r.onchange=()=>{prosodyRound=r.value;updateTraining()}
    method.onchange=()=>{prosodyMethod=method.value;updateTraining()}
    root.querySelector('.bar').append(r,method)
    const hint=document.createElement('small')
    hint.textContent='Recorded timing for all four conditions. A predicts both features. B, C and D use the indicated original features.'
    if(activeRound?.pair)hint.textContent='Round 5 · Default and Melody 5 share the same recorded timing, predicted energy and audio sampling seed. Only the pitch input changes.'
    if(draws)hint.textContent='Round '+draws.round+' · Match melody numbers across rounds to compare the same pitch choices. Timing is recorded and energy is predicted. Spread measures pitch variation in the audio relative to the original (1×). CER measures transcription errors. Hover for pitch correlation.'
    if(pitchMode)hint.textContent='Round 2 · Same timing, predicted energy and sampling seed. Compare 1×, 2× and 3× pitch variation. Context adds style, punctuation and position. Recorded pitch uses the original melody. Lower pitch error is closer to the recording.'
    root.querySelector('.bar').after(hint)
   }
   if(comparison){
    const select=document.createElement('select')
    select.id='samplingView'
    select.setAttribute('aria-label','Listening comparison')
    select.add(new Option('R'+comparison.rd+' · Acoustic sampling','comparison'))
    select.add(new Option('Training rounds · Pauses','rounds'))
    select.value=samplingView
    select.onchange=()=>{samplingView=select.value;updateTraining()}
    root.querySelector('.bar').append(select)
    if(showSampling){
     const hint=document.createElement('small')
     hint.textContent='Layers 2–8 · First row uses recorded timing, second uses predicted timing. Both sampling temperatures use top 250.'
     root.querySelector('.bar').after(hint)
    }
   }
  }
  else root.innerHTML='<div class="bar"><h2>04 · Checkpoint audio</h2></div><div class="empty audioStatus"></div><div id="sampleMetrics" class="metrics"></div>'
 }
 if(!clips.length){root.querySelector('.audioStatus').textContent=pending;return}
 for(const card of root.querySelectorAll('.reviewClip')){
  const versions=card.querySelector('.clipVersions')
  const rows=panels.map(p=>[p,p.clips.find(c=>c.id===card.dataset.clip)]).filter(([,c])=>c)
  function track(step,label,number,cer,saved){
   let button=versions.querySelector('[data-version="'+step+'"]')
   if(!button){
    button=document.createElement('button')
    button.type='button'
    button.className='clipPlay'
    button.dataset.version=step
    button.dataset.track=(prosody&&step!=='original'&&step!=='mimi'?'/api/syspin-prosody-samples/':prosody||run==='syspin-mimi8-large'?'/api/syspin-large-samples/':run==='syspin-mimi8-pause'?'/api/syspin-pause-samples/':run==='syspin-mimi8-scheduled'?'/api/syspin-scheduled-samples/':run==='syspin-mimi8-full'?'/api/syspin-full-samples/':run==='syspin-dac8-rerun'?'/api/syspin-retry-samples/':run==='syspin-dac8'?'/api/syspin-dac-samples/':run==='syspin-mimi8-depth'?'/api/syspin-depth-samples/':run==='syspin-mimi8-nohistory'?'/api/syspin-nohistory-samples/':run.startsWith('syspin-mimi8')?'/api/syspin-samples/':'/api/m32-samples/')+step+'/'+number+'.wav'
    button.dataset.label='clip '+number+', '+label
    button.title=button.dataset.label
    button.setAttribute('aria-pressed','false')
    button.setAttribute('aria-label','Play '+button.dataset.label)
    button.innerHTML='<i aria-hidden="true"></i><strong></strong><span title="ASR character error rate against the transcript"></span>'
    button.querySelector('strong').textContent=label.replace(/ updates$/,'')
    const original=versions.querySelector('[data-version="original"]')
    const anchor=step==='mimi'?original:versions.querySelector('[data-version="mimi"]')||original
    if(step==='original'||!anchor)versions.prepend(button)
    else anchor.after(button)
   }
   if(run.startsWith('syspin-dac8')||run.startsWith('syspin-mimi8')){
    const date=new Date(saved).toLocaleString('en-GB',{timeZone:'Asia/Kolkata',day:'numeric',month:'short',hour:'2-digit',minute:'2-digit',second:'2-digit'})+' IST'
    button.title=button.dataset.label+' · '+date
    const stamp=button.querySelector('span')
    stamp.title=date
    const source=run==='syspin-mimi8-large'&&step==='original'
    if(source)button.title=stamp.title='Original recording · Saved locally '+date
    stamp.textContent=(source?'Saved ':'')+clock(saved/1000)+' IST'
   }else button.querySelector('span').textContent='ASR CER '+(Number.isFinite(cer)?fmt(100*cer,2)+'%':'pending')
  }
  if(prosody){
   const clip=activeRound.clips.find(c=>c.id===card.dataset.clip)
   if(activeRound.pair){
    for(const [name,title] of [['original','Original'],['draw5','Melody 5'],['predicted-sampled','Default']]){
     const saved=name==='original'?clip.reference:clip.variants[name]
     if(!saved)continue
     const version=name==='original'?name:activeRound.round+'-'+name
     track(version,title,clip.number,null,saved)
     const player=versions.querySelector('[data-version="'+version+'"]')
     const label=player.querySelector('strong')
     label.textContent=title
     const value=clip.scores?.[name]
     const score=document.createElement('small')
     score.style.display='block'
     score.textContent=value==null?'CER pending':'CER '+value.toFixed(1)+'%'
     label.append(score)
    }
    versions.classList.add('manyRounds')
    continue
   }
   if(clip.reference)track('original','Original',clip.number,null,clip.reference)
   if(clip.mimi)track('mimi','Mimi reconstruction',clip.number,null,clip.mimi)
   if(draws){
    const tests=[['original','Original'],['predicted-sampled','MSE baseline'],['xcontext','Context'],['pitch-sampled','Recorded pitch'],...Array.from({length:5},(_,i)=>['draw'+(i+1),'Melody '+(i+1)])]
    for(const [name,title] of tests.reverse()){
     const row=clip.pitchDraws[name]
     if(!row)continue
     const version=name==='original'?name:activeRound.round+'-'+name
     track(version,title,clip.number,null,row.saved)
     const b=versions.querySelector('[data-version="'+version+'"]')
     b.title+=' · Correlation '+row.correlation.toFixed(2)
     const label=b.querySelector('strong')
     label.textContent=title
     const detail=document.createElement('small')
     detail.style.display='block'
     detail.textContent=row.spread.toFixed(2)+'× spread'
     const score=document.createElement('small')
     score.textContent=row.cer==null?'CER pending':'CER '+row.cer.toFixed(1)+'%'
     score.style.display='block'
     label.append(detail,score)
    }
    versions.classList.add('manyRounds')
    continue
   }
   if(pitchMode){
    const tests=[['1','2-predicted-sampled','1× baseline'],['2','2-x2','2× pitch'],['3','2-x3','3× pitch'],['context','2-xcontext','Context'],['recorded','2-pitch-sampled','Recorded pitch']]
    for(const [tag,version,title] of tests.reverse()){
     const row=clip.pitchTest[tag]
     if(!row)continue
     track(version,title,clip.number,null,row.saved)
     const player=versions.querySelector('[data-version="'+version+'"]')
     const error='Pitch error '+row.pitch_error_semitones.toFixed(2)+' semitones'
     player.title+=' · '+error+' · Pitch correlation '+row.decoded_r.toFixed(2)
     const label=player.querySelector('strong')
     label.textContent=title
     const value=document.createElement('small')
     value.style.display='block'
     value.textContent=row.pitch_error_semitones.toFixed(2)+' st error'
     label.append(value)
    }
    versions.classList.add('manyRounds')
    continue
   }
   const cases=[['predicted','A · Predicted'],['pitch','B · Original pitch'],['energy','C · Original energy'],['both','D · Both original']]
   for(const [key,title] of cases.reverse()){
    const name=key+'-'+prosodyMethod
    track(activeRound.round+'-'+name,title,clip.number,null,clip.variants[name])
   }
   versions.classList.add('manyRounds')
   continue
  }
  if(run==='syspin-mimi8-large'){
   const clip=rows[0][1]
   if(clip.reference)track('original','Original',clip.number,null,clip.reference)
   if(clip.mimi)track('mimi','Mimi reconstruction',clip.number,null,clip.mimi)
  }else track('original',run.startsWith('syspin-dac8')?'DAC reference':run.startsWith('syspin-mimi8')?'Mimi reference':'Original',rows[0][1].number,rows.find(([,v])=>Number.isFinite(v.originalCER))?.[1].originalCER,rows[0][1].reference)
  versions.classList.toggle('manyRounds',!!showSampling||rows.length>1)
  if(showSampling){
   const n=rows[0][1].number
   for(const mode of ['text','aligned'])for(const temp of ['8','6','0']){
    const name=mode+temp
    track('compare-'+comparison.rd+'-'+name,(mode==='aligned'?'Recorded':'Predicted')+' · '+(temp==='0'?'Greedy':'0.'+temp),n,null,comparison.saved[name][n-1])
   }
   versions.querySelector('[data-version="original"]').style.gridColumn='1 / -1'
   continue
  }
  for(const [p,c] of rows.reverse()){
   if(run==='syspin-mimi8-large'){
    track(p.step,'R'+p.round+' · Recorded timing',c.number,null,c.saved)
   }else if(run==='syspin-mimi8-pause'){
    if(c.aligned)track(p.step+'-aligned','R'+p.round+' · Recorded timing',c.number,null,c.aligned)
    if(c.plain)track(p.step+'-plain','R'+p.round+' · Pauses off',c.number,null,c.plain)
    track(p.step,'R'+p.round+' · Pauses on',c.number,null,c.saved)
   }else track(p.step,'R'+p.round+' · '+fmt(p.step)+' updates',c.number,c.cer,c.saved)
  }
 }
 if(!draws)pageClipVersions(root)
}
