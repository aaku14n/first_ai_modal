from bridge import submit
submit("stage.py",{},other=['features.py'],guard="""assert not Path('data.pkl').exists() and not Path('train10.log').exists()
assert json.loads(Path('stage.json').read_bytes())['phase']=='Downloaded'""")
