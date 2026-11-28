import pathlib,json,hashlib
root=pathlib.Path(__file__).resolve().parent
run=root/'runs/smoke-first3-budget10'
completed=json.loads((run/'completed.json').read_text())
trace=json.loads((run/'trace.json').read_text())
environment=json.loads((run/'environment.json').read_text())
assets=json.loads((root/'receipts/planning-assets.json').read_text())
source=json.loads((root/'receipts/source-receipt.json').read_text())
assert completed['completed'] and len(trace)==3
assert [t['index'] for t in trace]==[0,1,2]
assert [t['target'] for t in trace]==environment['targets']
assert all(0<=t['observed_calls']<=10 for t in trace)
assert completed['successes']==sum(t['success'] for t in trace)
assert completed['total_calls']==sum(t['observed_calls'] for t in trace)
assert all(t.get('leaves_in_stock') for t in trace if t['success'])
assert all(a.get('status','available')=='available' for a in assets)
report={'scope':'Retro* pretrained compatibility smoke; first 3 official targets, max 10 calls each; not a full paper reproduction','commit':source['commit'],'summary':completed,'results':trace,'environment':environment,'assets':assets,'full_190_started':False,'historical_environment_claim':False,'counting_note':'Original reported iteration count retained separately from instrumented model.run calls. No-open-node termination can overcount by one.','source_changes':[],'runner_sha256':{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ['smoke_runner.py','run_smoke.sh','verify_environment.py','verify_source.py']}}
for f in source['files']:
    assert hashlib.sha256((root/'source'/f['path']).read_bytes()).hexdigest()==f['sha256'],f['path']
out=pathlib.Path('<WINDOWS_HOME>/workspace/LatentState/RetroStar兼容试跑结果.json')
out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(out)
print(json.dumps(completed))
