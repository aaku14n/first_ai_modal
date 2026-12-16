"""Local, durable telemetry with event-driven browser delivery. No GPU control."""
import hashlib
import json
import math
import os
import secrets
import sqlite3
import threading
import time
import unicodedata
from pathlib import Path
from urllib.request import Request, urlopen

DEFAULT_RULES = {'validation_rise_pct': 2.0, 'validation_patience': 3,
                 'gradient_clip_pct': 25.0, 'cap_hit_pct': 50.0,
                 'min_generation_samples': 5, 'stale_seconds': 45.0,
                 'verification_backlog': 10, 'cer_candidate_pct': 25.0}
METRICS = {
 'Learning': ['train_loss','val_a_loss','val_b_loss','legacy_val_loss','per_speaker_loss','codebook_losses','eos_loss','lr','grad_pre','grad_post','clip_pct','update_weight_ratio','nonfinite_count','early_stop_streak','optimization_loss','guidance_loss','guidance_text_grad_norm','text_encoder_grad_norm','timing_frame_coverage_pct','timing_clip_coverage_pct','attention_word_mass_teacher_pct','attention_word_mass_free_pct','word_attention_details','word_attention_step'],
 'Speech': ['cer_pct','wer_pct','evaluated_prompts','checked_prompts','failed_checks','planned_prompts','exact_matches','text_swap_delta_pct','teacher_forced_accuracy','free_running_accuracy','eos_pct','cap_hit_pct','generation_samples','duration_ratio','silence_pct','repetition_pct','duplicate_outputs'],
 'Performance': ['clips_per_second','frames_per_second','gpu_pct','gpu_memory_gib','data_wait_seconds','training_seconds','sample_seconds','upload_seconds','verification_seconds','round_seconds','ttfa_p50_ms','ttfa_p95_ms','ttfa_p99_ms','latency_requests','rtf','playback_stalls','inter_frame_p95_ms','gap_eval_seconds'],
 'Run health': ['encoded_clips','planned_encode_clips','round','training_clips','unique_clips','presentations','batch_size','microbatch_size','verification_backlog','download_failures','invalid_clips','speaker_share_max_pct','backup_verified_step','backup_age_seconds','cost_estimate_usd','monitor_preflight_ready','timing_labels_completed','timing_labels_total','timing_labels_with_words']}


METRICS["E4"] = [
    *[f"accuracy_book{i}_pct" for i in range(1,5)],
    *[f"validation_book{i}" for i in range(1,5)],
    "validation_book1_mean5", "selection_loss", "swap_gap", "focus_mae",
]

def normalized(text):
    return ' '.join(''.join(' ' if unicodedata.category(c).startswith('P') else c
                            for c in unicodedata.normalize('NFC', text).lower()).split())


def distance(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1]+1, row[j]+1, row[j-1]+(x != y)))
        row = nxt
    return row[-1]


def speech_scores(samples):
    checked = [s for s in samples if s.get('recognized') is not None and s.get('category') in ('val_a','val_b','unseen_legacy','unseen') and normalized(s.get('expected',''))]
    words = chars = we = ce = matches = 0
    for s in checked:
        a, b = normalized(s.get('expected','')), normalized(s['recognized'])
        if not a:
            continue
        words += len(a.split()); chars += len(a.replace(' ',''))
        we += distance(a.split(), b.split()); ce += distance(a.replace(' ',''), b.replace(' ',''))
        matches += a == b
    return {'wer_pct': 100*we/words if words else None, 'cer_pct': 100*ce/chars if chars else None,
            'evaluated_prompts': len(checked), 'exact_matches': matches}


def alerts(points, rules, heartbeat=None, state='waiting'):
    out = []
    def add(code, severity, message, step):
        out.append({'id':f'{code}:{step}', 'severity':severity, 'message':message, 'step':step})
    if not points:
        return out
    latest = points[-1]; m = latest['metrics']; step = latest['step']
    if (m.get('nonfinite_count') or 0) > 0:
        add('nonfinite','critical','Non-finite values detected. Pause updates and inspect the failing calculation.',step)
    for key in ('val_a_loss','val_b_loss','legacy_val_loss'):
        vals = [(p['step'],p['metrics'][key]) for p in points if p['metrics'].get(key) is not None]
        n = int(rules['validation_patience'])
        if len(vals) >= n+1:
            best = min(v for _,v in vals)
            tail = [v for _,v in vals[-n:]]
            if all(v > best*(1+rules['validation_rise_pct']/100) for v in tail):
                add(key,'warning',f'{key.replace("_"," ")}: {n} checks above best by more than {rules["validation_rise_pct"]:g}%. Review before extending training.',vals[-1][0])
    if (m.get('clip_pct') or 0) > rules['gradient_clip_pct']:
        add('clipping','warning','Frequent gradient clipping. Compare norms, loss and learning rate.',step)
    if (m.get('generation_samples') or 0) >= rules['min_generation_samples'] and (m.get('cap_hit_pct') or 0) > rules['cap_hit_pct']:
        add('cap','warning','Many generated clips hit the length limit. Inspect stopping and repetition.',step)
    if (m.get('duplicate_outputs') or 0) > 0:
        add('duplicate','warning','Different prompts produced identical output. Inspect silence, cache binding and text conditioning.',step)
    if m.get('text_swap_delta_pct') is not None and m['text_swap_delta_pct'] < 1:
        add('textswap','warning','Weak measured text-swap sensitivity. Investigate; this alone does not prove an implementation bug.',step)
    if (m.get('verification_backlog') or 0) > rules['verification_backlog']:
        add('backlog','warning','Transcript verification is falling behind generation.',step)
    if m.get('download_failures',0) or m.get('invalid_clips',0):
        add('data','warning','Data failures reported. Check missing or invalid examples.',step)
    if state == 'running' and heartbeat and time.time()-heartbeat > rules['stale_seconds']:
        add('stale','warning','Worker heartbeat is stale. Training state is unknown; check the worker connection.',step)
    return out


class Monitor:
    def __init__(self, root):
        self.root = Path(root); self.folder = self.root.parent/'monitor'; self.folder.mkdir(exist_ok=True)
        self.db = self.folder/'telemetry.sqlite3'
        self.condition = threading.Condition(); self.revision = 0
        tokenpath = self.folder/'.ingest-token'
        if not tokenpath.exists():
            fd = os.open(tokenpath, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
            with os.fdopen(fd,'w') as f: f.write(secrets.token_urlsafe(32))
        self.token = tokenpath.read_text().strip()
        with self.connect() as c:
            c.executescript('''CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, identity TEXT, label TEXT, state TEXT, heartbeat REAL);
            CREATE TABLE IF NOT EXISTS points(run TEXT, step INTEGER, metrics TEXT, updated REAL, PRIMARY KEY(run,step));
            CREATE TABLE IF NOT EXISTS samples(run TEXT, step INTEGER, prompt TEXT, payload TEXT, PRIMARY KEY(run,step,prompt));
            CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS run_status(run TEXT PRIMARY KEY, payload TEXT);
            CREATE TABLE IF NOT EXISTS acknowledgments(run TEXT, alert TEXT, time REAL, PRIMARY KEY(run,alert));''')
        self.historical = self.read_history()

    def connect(self):
        c = sqlite3.connect(self.db,timeout=10); c.row_factory=sqlite3.Row
        return c

    def changed(self):
        with self.condition:
            self.revision += 1; self.condition.notify_all()

    def ingest(self, payload):
        # E4 records the canonical metrics and optimizer state outside this display store.
        if payload.get("identity", {}).get("experiment") != "syspin-e4":
            return self._ingest(payload)
        try:
            return self._ingest(payload)
        except Exception as exc:
            # Preserve diagnostics without putting credentials or payloads in logs.
            import sys
            print("E4 dashboard event skipped", payload.get("step"), type(exc).__name__, file=sys.stderr, flush=True)
            return None

    def _ingest(self, payload):
        identity = payload.get('identity',{})
        fields = ('experiment','branch','dataset_hash','architecture_hash')
        if any(not isinstance(identity.get(k),str) or not identity[k] for k in fields):
            raise ValueError('Four non-empty identity fields are required')
        identity = {k:identity[k] for k in fields}
        run = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24]
        step = payload.get('step')
        if type(step) is not int or step < 0: raise ValueError('step must be a non-negative integer')
        metrics = payload.get('metrics',{})
        if not isinstance(metrics,dict): raise ValueError('metrics must be an object')
        json.dumps(metrics,allow_nan=False)
        known = {x for keys in METRICS.values() for x in keys}
        for k,v in metrics.items():
            if k not in known: raise ValueError('Unknown metric: '+k)
            if k not in ('per_speaker_loss','codebook_losses','word_attention_details') and v is not None and (type(v) not in (int,float) or not math.isfinite(v)):
                raise ValueError('Metrics must be finite numbers or null')
        state = payload.get('state','running')
        if state not in ('running','paused','finished','failed','waiting'): raise ValueError('Invalid state')
        now=time.time()
        with self.connect() as c:
            prior=c.execute('SELECT * FROM runs WHERE id=?',(run,)).fetchone()
            # Evaluator results must not fake a training heartbeat or change its state.
            worker = payload.get('source','worker') == 'worker'
            heartbeat = now if worker else (prior['heartbeat'] if prior else None)
            if not worker: state = prior['state'] if prior else 'waiting'
            c.execute('INSERT INTO runs VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET label=excluded.label,state=excluded.state,heartbeat=excluded.heartbeat',
                      (run,json.dumps(identity),payload.get('label',prior['label'] if prior else identity['experiment']+' · '+identity['branch']),state,heartbeat))
            if worker and 'status' in payload:
                status = payload['status']
                if not isinstance(status, dict) or any(k not in ('phase', 'detail', 'gpu_allocated') for k in status):
                    raise ValueError('Invalid run status fields')
                if any(not isinstance(status[k], str) or len(status[k]) > 600 for k in ('phase', 'detail') if k in status):
                    raise ValueError('Run status text must be short strings')
                if 'gpu_allocated' in status and type(status['gpu_allocated']) is not bool:
                    raise ValueError('Allocation status must be boolean')
                c.execute('INSERT OR REPLACE INTO run_status VALUES(?,?)', (run, json.dumps(status)))
            old=c.execute('SELECT metrics FROM points WHERE run=? AND step=?',(run,step)).fetchone()
            combined=json.loads(old['metrics']) if old else {}; combined.update(metrics)
            for sample in payload.get('samples',[]):
                if not isinstance(sample.get('prompt_id'),str): raise ValueError('sample prompt_id required')
                if not isinstance(sample.get('expected',''),str): raise ValueError('expected must be text')
                if sample.get('category') not in ('familiar','val_a','val_b','unseen','unseen_legacy','text_swap'): raise ValueError('Unknown sample category')
                if sample.get('recognized') is not None and not isinstance(sample['recognized'],str): raise ValueError('recognized must be text or null')
                file=sample.get('file')
                if file and (Path(file).is_absolute() or '..' in Path(file).parts or Path(file).suffix!='.wav'):
                    raise ValueError('Sample file must be a relative WAV path')
                c.execute('INSERT OR REPLACE INTO samples VALUES(?,?,?,?)',(run,step,sample['prompt_id'],json.dumps(sample,ensure_ascii=False)))
            samples=[json.loads(s[0]) for s in c.execute('SELECT payload FROM samples WHERE run=? AND step=?',(run,step))]
            if samples: combined.update(speech_scores(samples))
            c.execute('INSERT OR REPLACE INTO points VALUES(?,?,?,?)',(run,step,json.dumps(combined,allow_nan=False),now))
        self.changed(); return run

    def read_history(self):
        path=self.root.parent/'analysis'/'training-dashboard-data.json'
        if not path.exists(): return []
        raw=json.loads(path.read_text()); result=[]
        for key,label in [('original','Previous full run · 0–63'),('control','Learning-rate trial · control'),('low','Learning-rate trial · lower rate')]:
            points=[]
            for p in raw['series'].get(key,[]):
                m={new:p.get(old) for old,new in [('round','round'),('train','train_loss'),('val','legacy_val_loss'),('lr','lr'),('batch','batch_size'),('microbatch','microbatch_size'),('clips','training_clips'),('unique','unique_clips'),('presentations','presentations'),('gpu_peak_gib','gpu_memory_gib')]}
                samples=[]
                samplepath=self.root/Path(p['sample']).parent/'samples.json' if p.get('sample') else None
                if samplepath and samplepath.exists():
                    for i,s in enumerate(json.loads(samplepath.read_text())):
                        samples.append({'prompt_id':str(i),'category':'familiar' if s.get('text_category')=='training_sentence' else 'unseen_legacy',
                                        'expected':s.get('text',''),'recognized':p.get('recognized') if Path(s.get('file','')).name==Path(p['sample']).name else None,
                                        'file':str(samplepath.parent.relative_to(self.root)/Path(s['file']).name),
                                        'duration_seconds':s.get('audio_seconds'), 'capped':s.get('hit_frame_limit')})
                if not samples and p.get('sample'):
                    samples=[{'prompt_id':'weather','category':'unseen_legacy','expected':p.get('expected',''),'recognized':p.get('recognized'),'file':p['sample']}]
                m.update(speech_scores(samples)); m['planned_prompts']=3
                m['generation_samples']=len(samples)
                caps=[s['capped'] for s in samples if s.get('capped') is not None]
                m['cap_hit_pct']=sum(caps)/len(caps)*100 if caps else None
                timing=next((t for t in raw.get('timings',[]) if t.get('round')==p['round']),{}) if key=='original' else {}
                for k in ('training_seconds','sample_seconds','upload_seconds','verification_seconds'):
                    m[k]=timing.get(k)
                m['round_seconds']=timing.get('total_seconds')
                points.append({'step':p['update'],'metrics':m,'samples':samples,'checkpoint':p.get('checkpoint')})
            result.append({'id':'history-'+key,'label':label,'state':'archived','identity':{'experiment':'archived-review','branch':key,'dataset_hash':'not imported','architecture_hash':'not imported'},'heartbeat':None,'historical':True,'points':points})
        return result

    def snapshot(self):
        with self.connect() as c:
            settings={r['key']:json.loads(r['value']) for r in c.execute('SELECT * FROM settings')}
            rules=DEFAULT_RULES|settings.get('rules',{})
            runs=[]
            for row in c.execute('SELECT rowid AS created_order, * FROM runs ORDER BY rowid'):
                r=dict(row); r['identity']=json.loads(r['identity']); r['historical']=False
                status = c.execute('SELECT payload FROM run_status WHERE run=?', (r['id'],)).fetchone()
                r['status'] = json.loads(status[0]) if status else None
                r['points']=[]
                for p in c.execute('SELECT * FROM points WHERE run=? ORDER BY step',(r['id'],)):
                    r['points'].append({'step':p['step'],'metrics':json.loads(p['metrics']), 'updated':p['updated'],
                         'samples':[json.loads(s[0]) for s in c.execute('SELECT payload FROM samples WHERE run=? AND step=?',(r['id'],p['step']))]})
                runs.append(r)
            ack={(r['run'],r['alert']) for r in c.execute('SELECT * FROM acknowledgments')}
        for r in runs+self.historical:
            r['alerts']=alerts(r['points'],rules,r['heartbeat'],r['state'])
            for a in r['alerts']: a['acknowledged']=(r['id'],a['id']) in ack
        return {'revision':self.revision,'server_time':time.time(),'runs':runs+self.historical,'rules':rules,'metrics':METRICS}

    def action(self,payload):
        with self.connect() as c:
            if payload.get('action')=='acknowledge':
                c.execute('INSERT OR REPLACE INTO acknowledgments VALUES(?,?,?)',(payload['run'],payload['alert'],time.time()))
            elif payload.get('action')=='rules':
                proposed=payload['rules']
                for k,v in proposed.items():
                    if k not in DEFAULT_RULES or type(v) not in (int,float) or not math.isfinite(v) or v<=0:
                        raise ValueError('Invalid rule value')
                    if k in ('validation_patience','min_generation_samples','verification_backlog') and (int(v)!=v or v>1000): raise ValueError('Count must be a positive integer below 1001')
                c.execute('INSERT OR REPLACE INTO settings VALUES(?,?)',('rules',json.dumps(DEFAULT_RULES|proposed)))
            else: raise ValueError('Unknown action')
        self.changed()


class TelemetryClient:
    """Worker/evaluator adapter. Use an SSH tunnel for remote workers; never public port exposure."""
    def __init__(self, identity, token, endpoint='http://127.0.0.1:8790/api/monitor/ingest'):
        self.identity,self.token,self.endpoint=identity,token,endpoint
    def emit(self,step,metrics=None,**kwargs):
        payload={'identity':self.identity,'step':step,'metrics':metrics or {},**kwargs}
        req=Request(self.endpoint,data=json.dumps(payload,allow_nan=False).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+self.token})
        with urlopen(req,timeout=3) as response: return json.load(response)
