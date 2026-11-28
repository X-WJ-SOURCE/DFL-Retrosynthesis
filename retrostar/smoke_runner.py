import os, sys, pathlib, pickle, json, hashlib, platform, time, random
root=pathlib.Path('/mnt/d/LatentState-assets/retrostar-reproduction')
source=root/'source'; run=root/'runs'/'smoke-first3-budget10'
assets=json.loads((root/'receipts/planning-assets.json').read_text())
assert len(assets)==5
expected={
    'dataset/routes_possible_test_hard.pkl':(156273,'f1e36a02'),
    'saved_models/best_epoch_final_4.pt':(1050492,'248e515d'),
    'one_step_model/template_rules_1.dat':(88916403,'27382c9e'),
    'dataset/origin_dict.csv':(1292471932,'13b9378e'),
    'one_step_model/saved_rollout_state_1_2048.ckpt':(786637894,'f8a0fc96')
}
assert {a['name'] for a in assets}==set(expected)
for asset in assets:
    assert (asset['bytes'],asset['crc32'])==expected[asset['name']]
# Mirror assets with original ZIP size+CRC agreement are admitted only for compatibility smoke, not strict 190-target reproduction.
for asset in assets:
    h=hashlib.sha256()
    with (source/asset['name']).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    assert h.hexdigest()==asset['sha256'],asset['name']
run.mkdir(parents=True,exist_ok=False)
os.chdir(str(run))
for p in [source,source/'retro_star/packages/mlp_retrosyn',source/'retro_star/packages/rdchiral']:
    sys.path.insert(0,str(p))
original=source/'dataset/routes_possible_test_hard.pkl'
routes=pickle.loads(original.read_bytes())
assert len(routes)==190 and len(set(r[0].split('>')[0] for r in routes))==190
subset=run/'first3.pkl'; subset.write_bytes(pickle.dumps(routes[:3],protocol=4))
sys.argv=['retro_plan.py','--use_value_fn','--gpu','-1','--seed','1234','--iterations','10','--expansion_topk','50','--test_routes',str(subset),'--starting_molecules',str(source/'dataset/origin_dict.csv'),'--mlp_templates',str(source/'one_step_model/template_rules_1.dat'),'--mlp_model_dump',str(source/'one_step_model/saved_rollout_state_1_2048.ckpt'),'--save_folder',str(source/'saved_models'),'--result_folder',str(run/'results')]
import torch, numpy as np, pandas as pd, rdkit, networkx, graphviz
import retro_star.retro_plan as entry
from retro_star.utils import setup_logger
np.random.seed(1234); torch.manual_seed(1234); random.seed(1234)
setup_logger('plan.log')
manifest={'scope':'compatibility smoke only, original first three in order; not 190-target evaluation','python':sys.version,'platform':platform.platform(),'versions':{'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__,'rdkit':rdkit.__version__,'networkx':networkx.__version__,'graphviz':graphviz.__version__},'env':{k:os.environ.get(k) for k in ['PYTHONHASHSEED','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']},'torch_threads':torch.get_num_threads(),'argv':sys.argv,'test_sha256':hashlib.sha256(original.read_bytes()).hexdigest(),'targets':[r[0].split('>')[0] for r in routes[:3]],'patches':'No source edits. Wrap model.run for call count and planner return for incremental trace only.','budget_semantics':'At most 10 actual model.run calls per target; original success and no-open-node early stopping retained. Completion means execution completed, not that a route was found.','asset_verification':assets,'admission':'Compatibility smoke only. Mirror assets may have size/CRC agreement without original-package cryptographic identity.'}
(run/'environment.json').write_text(json.dumps(manifest,indent=2))
trace=[]; calls=[0]; prepare_mlp=entry.prepare_mlp; prepare_planner=entry.prepare_molstar_planner
def instrument_mlp(*args,**kwargs):
    model=prepare_mlp(*args,**kwargs); original_run=model.run
    def counted(*a,**k):
        calls[0]+=1
        return original_run(*a,**k)
    model.run=counted
    return model

def instrument_planner(*args,**kwargs):
    planner=prepare_planner(*args,**kwargs); stock=kwargs['starting_mols']
    manifest['stock_unique_count']=len(stock)
    (run/'environment.json').write_text(json.dumps(manifest,indent=2))
    def planned(target,index=0):
        before=calls[0]; start=time.time(); success,msg=planner(target,index)
        observed=calls[0]-before
        assert observed<=10 and observed<=msg[1]<=observed+1,(observed,msg[1])
        # The unmodified loop reports one extra iteration if it finds no open node before expansion.
        route=msg[0]; record={'index':index,'target':target,'success':bool(success),'reported_calls':int(msg[1]),'observed_calls':observed,'elapsed_seconds':time.time()-start}
        if success:
            leaves=[m for m,c in zip(route.mols,route.children) if c is None]
            assert all(m in stock for m in leaves)
            assert np.isclose(sum(route.costs.values()),route.total_cost)
            record.update(total_cost=float(route.total_cost),reaction_count=int(route.length),leaves_in_stock=True,route=route.serialize(),molecules=route.mols,children=route.children)
        trace.append(record)
        (run/'trace.json').write_text(json.dumps(trace,indent=2))
        print('SMOKE_TARGET',json.dumps(record),flush=True)
        return success,msg
    return planned
entry.prepare_mlp=instrument_mlp;entry.prepare_molstar_planner=instrument_planner
try:
    entry.retro_plan()
except Exception as error:
    import traceback
    (run/'failed.json').write_text(json.dumps({'error_type':type(error).__name__,'error':str(error),'traceback':traceback.format_exc(),'model_calls_before_error':calls[0]},indent=2))
    raise
assert len(trace)==3
with (run/'results/plan.pkl').open('rb') as saved:
    saved_result=pickle.load(saved)
assert list(saved_result['succ'])==[t['success'] for t in trace]
assert list(saved_result['iter'])==[t['reported_calls'] for t in trace]
assert len(saved_result['routes'])==3
for i,t in enumerate(trace):
    route=saved_result['routes'][i]
    if t['success']:
        assert route.serialize()==t['route']
        assert np.isclose(saved_result['route_costs'][i],t['total_cost'])
        assert saved_result['route_lens'][i]==t['reaction_count']
    else:
        assert route is None and saved_result['route_costs'][i] is None and saved_result['route_lens'][i] is None
(run/'completed.json').write_text(json.dumps({'completed':True,'targets':3,'successes':sum(t['success'] for t in trace),'total_calls':sum(t['observed_calls'] for t in trace)},indent=2))
