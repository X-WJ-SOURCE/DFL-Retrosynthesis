import json
import pathlib
import pickle
import sys
import math
import os
import pandas as pd

root = pathlib.Path('/mnt/d/LatentState-assets/retrostar-reproduction')
sys.path.insert(0, str(root/'source'))
from retro_star.alg.syn_route import SynRoute
source = root/'source'
with (source/'dataset/routes_possible_test_hard.pkl').open('rb') as f:
    experts = pickle.load(f)
assert len(experts) == 190
stock = set(pd.read_csv(str(source/'dataset/origin_dict.csv'))['mol'])
run_base = pathlib.Path(os.environ.get('RUN_BASE', str(root/'runs/full-190-checkpoint')))
summary = {}
for method, paper in [('retrostar', (165, 156.58, 50, 112)), ('retrostar0', (151, 208.58, 52, 102))]:
    run = run_base/method
    assert (run/'exit-code.txt').read_text().strip() == '0'
    with (run/'results/plan.pkl').open('rb') as f:
        result = pickle.load(f)
    assert set(result) == {'succ', 'cumulated_time', 'iter', 'routes', 'route_costs', 'route_lens'}
    assert all(len(v) == 190 for v in result.values())
    shorter = success = 0
    route_integrity_anomalies = []
    valid_success = 0
    cases = []
    for i, expert in enumerate(experts):
        target = expert[0].split('>')[0]
        calls = int(result['iter'][i])
        assert 0 <= calls <= 500
        ok = bool(result['succ'][i])
        planned = result['routes'][i]
        row = {'index': i, 'target': target, 'success': ok, 'reported_iterations': calls}
        if ok:
            success += 1
            assert isinstance(planned, SynRoute) and planned.target_mol == target
            assert planned.length == result['route_lens'][i]
            assert math.isclose(planned.total_cost, result['route_costs'][i], rel_tol=1e-6, abs_tol=1e-6)
            if planned.length != len(planned.costs) or not math.isclose(planned.total_cost, sum(planned.costs.values()), rel_tol=1e-6, abs_tol=1e-6):
                route_integrity_anomalies.append({'index': i, 'length': planned.length, 'cost_entries': len(planned.costs), 'total_cost': planned.total_cost, 'sum_cost_entries': sum(planned.costs.values())})
            leaves = [mol for mol, children in zip(planned.mols, planned.children) if children is None]
            assert leaves
            non_stock_leaves = [mol for mol in leaves if mol not in stock]
            if non_stock_leaves:
                route_integrity_anomalies.append({'index': i, 'non_stock_leaves': non_stock_leaves})
            node_count = len(planned.mols)
            assert len(planned.parents) == len(planned.children) == len(planned.values) == len(planned.templates) == node_count
            visited = set()
            pending = [0]
            bad_edges = []
            while pending:
                node = pending.pop()
                if node in visited:
                    bad_edges.append(node)
                    continue
                visited.add(node)
                for child in planned.children[node] or []:
                    if not 0 <= child < node_count or planned.parents[child] != node:
                        bad_edges.append(child)
                    else:
                        pending.append(child)
            reaction_nodes = {node for node, children in enumerate(planned.children) if children is not None}
            if bad_edges or len(visited) != node_count or set(planned.costs) != reaction_nodes or planned.length != len(reaction_nodes):
                route_integrity_anomalies.append({'index': i, 'bad_edges': bad_edges, 'unreachable_nodes': sorted(set(range(node_count)) - visited), 'reaction_nodes': len(reaction_nodes), 'length': planned.length, 'cost_nodes': len(planned.costs)})
            is_shorter = planned.length < len(expert)
            shorter += is_shorter
            row.update(route_length=planned.length, expert_length=len(expert), route_cost=planned.total_cost, shorter=is_shorter, leaves_in_stock=not non_stock_leaves)
        else:
            assert planned is None and result['route_costs'][i] is None and result['route_lens'][i] is None
        if ok and row['leaves_in_stock'] and not any(item['index'] == i for item in route_integrity_anomalies):
            valid_success += 1
        cases.append(row)
    stats = {'count': 190, 'success': success, 'route_valid_success': valid_success, 'success_rate_percent': success/190*100, 'mean_reported_iterations_all_targets': sum(r['reported_iterations'] for r in cases)/190, 'shorter': shorter, 'better': None, 'route_integrity_anomalies': route_integrity_anomalies, 'paper': {'success': paper[0], 'mean_iterations': paper[1], 'shorter': paper[2], 'better': paper[3]}, 'comparison_note': 'Expert reactions have empty probability fields (>>), so expert costs and better-route counts cannot be computed from this dataset.', 'cases': cases}
    (run/'evaluation.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    summary[method] = {key: value for key, value in stats.items() if key != 'cases'}
(run_base/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print(json.dumps(summary, ensure_ascii=False, indent=2))
