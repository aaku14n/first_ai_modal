from bridge import submit,run,time
for _ in range(45):
 a=run("""os.chdir(d/'run')
s=json.loads(Path('stage.json').read_bytes())
send([s, Path('stage.log').read_text().splitlines()[-6:] if s['phase']=='Error' else []])""")
 print(a,flush=True)
 if a[0]['phase']=='Ready':break
 if a[0]['phase']=='Error':raise RuntimeError('stage failed')
 time.sleep(7)
else:raise TimeoutError()
submit('train10.py',{},other=['optimization.py','model.py','schedule_test.py','pauses.py'],guard="""
assert not Path('train10.log').exists() and not Path('resume10.pt').exists()
s=json.loads(Path('stage.json').read_bytes())
assert s['training']==74918 and s['pitch_targets']>0 and s['energy_targets']>0 and s['test']==[91,87,90,90]
""")
