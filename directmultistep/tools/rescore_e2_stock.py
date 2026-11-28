import ast
import hashlib
import io
import json
import os
import pickle
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

R = Path('/mnt/d/LatentState-assets/directmultistep-reproduction')
O = R / ('preflight/rescore-e2-stock-' + str(time.time_ns()))
O.mkdir()
sys.path.insert(0, str(R / 'source/src'))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p, value):
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')

def snapshot(base):
    return {str(p.relative_to(base)): sha(p) for p in sorted(base.rglob('*')) if p.is_file()}

class PrimitiveUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError('Global objects forbidden')
    def persistent_load(self, pid):
        raise pickle.UnpicklingError('Persistent IDs forbidden')

rec = {'started_utc': datetime.now(timezone.utc).isoformat(), 'output_directory': str(O),
       'command_argv': sys.argv, 'launcher_command': 'wsl -d Ubuntu -- bash /mnt/d/LatentState-assets/directmultistep-reproduction/tools/rescore_e2_stock.sh',
       'python_command': [str(R / 'preflight/venv/bin/python'), '-u', str(R / 'tools/rescore_e2_stock.py')],
       'conditions': {'dataset': 'n1', 'indices': [0, 1, 2], 'beam': 5, 'check_stock': True, 'check_true_reacs': False, 'starting_material': None, 'denominator': 3},
       'model_loaded': False, 'generation_calls': 0, 'exit_code': 1}
try:
    protected_dirs = [R / 'preflight/run-n1-first-beam5', R / 'preflight/run-e2-n1-indices012-beam5', R / 'source/src']
    before = {str(p): snapshot(p) for p in protected_dirs}
    plan = R / 'DirectMultiStep复现方案.md'
    plan_before = sha(plan)
    audit_path = R / 'receipts/20261126-official-stock-audit.json'
    audit = json.loads(audit_path.read_text())
    assert audit['status'] == 'PASS_STOCK_READY'
    n1 = next(x for x in audit['datasets'] if x['dataset'] == 'n1')
    stock_path, dataset_path = Path(n1['stock_path']), Path(n1['reference_path'])
    assert sha(stock_path) == n1['sha256']
    assert sha(dataset_path) == n1['reference_digest']['sha256']
    for name, digest in audit['source_artifacts'].items():
        assert sha(Path(name)) == digest['sha256']
    rec['verified_inputs'] = {str(p): {'sha256': sha(p), 'bytes': p.stat().st_size} for p in [stock_path, dataset_path, audit_path, Path(__file__), R / 'tools/rescore_e2_stock.sh', R / 'source/src/directmultistep/generation/eval.py']}
    rec['source_commit'] = subprocess.check_output(['git', '-C', str(R / 'source'), 'rev-parse', 'HEAD'], text=True).strip()
    data = PrimitiveUnpickler(io.BytesIO(dataset_path.read_bytes())).load()
    assert isinstance(data, tuple) and len(data) == 4 and all(isinstance(x, list) and len(x) == 10000 for x in data)
    from directmultistep.utils.io import load_commercial_stock
    from directmultistep.utils.post_process import (find_valid_paths, canonicalize_path_string, canonicalize_paths, remove_repetitions_within_beam_result, find_paths_with_commercial_sm, find_paths_with_correct_product_and_reactants, process_path_single, find_matching_paths, find_top_n_accuracy)
    from directmultistep.generation.eval import ModelEvaluator
    stock = load_commercial_stock(stock_path)
    assert len(stock) == n1['canonical_unique'] == 13432
    raw, safe, samples, errors = [], [], [], []
    E = R / 'preflight/run-e2-n1-indices012-beam5'
    for index in [0, 1, 2]:
        d = E / ('index-%03d' % index)
        complete = json.loads((d / 'complete.json').read_text())
        assert all(sha(d / name) == digest for name, digest in complete['hashes'].items())
        s = json.loads((d / 'input-reference.json').read_text())
        assert s['index'] == index and s['target'] == data[0][index] and s['reference_route'] == data[2][index]
        assert s['reference_starting_material_not_given'] == data[1][index] and s['reference_steps_not_given'] == data[3][index]
        ast.literal_eval(s['reference_route'])
        b = json.loads((d / 'raw-candidates-with-scores.json').read_text())
        assert isinstance(b, list) and len(b) == 1 and len(b[0]) == 5
        accepted = []
        for rank, pair in enumerate(b[0], 1):
            assert isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str) and isinstance(pair[1], (int, float))
            try:
                ast.literal_eval(pair[0])
                accepted.append(tuple(pair))
            except Exception as exc:
                errors.append({'index': index, 'raw_rank': rank, 'error': repr(exc)})
        raw.extend(b)
        safe.append(accepted)
        samples.append(s)
    save(O / 'saved-raw-candidates-with-scores.json', raw)
    save(O / 'input-references.json', samples)
    products = [s['target'] for s in samples]
    refs = [canonicalize_path_string(s['reference_route']) for s in samples]
    valid = find_valid_paths(safe)
    canonical = canonicalize_paths(valid)
    unique = remove_repetitions_within_beam_result(canonical)
    available = find_paths_with_commercial_sm(unique, stock)
    processed = find_paths_with_correct_product_and_reactants(available, products, None)
    no_stock = process_path_single(valid, products, None, None)
    assert processed == process_path_single(valid, products, None, stock)
    stages = {'valid': valid, 'canonicalized': canonical, 'unique_before_stock': unique, 'available_after_stock': available, 'processed_stock': processed, 'processed_no_stock_control': no_stock}
    save(O / 'candidate-stages.json', stages)
    def ranks(paths, references):
        exact, perm = find_matching_paths(paths, references)
        return {'exact_ranks': exact, 'permutation_ranks': perm,
                'denominator': len(references),
                'exact_counts': {str(k): sum(x is not None and x <= k for x in exact) for k in range(1, 6)},
                'permutation_counts': {str(k): sum(x is not None and x <= k for x in perm) for k in range(1, 6)},
                'exact_percent': find_top_n_accuracy(exact, [1, 2, 3, 4, 5]),
                'permutation_percent': find_top_n_accuracy(perm, [1, 2, 3, 4, 5])}
    def official(directory, beams, prods, references, expected_valid, expected_processed):
        directory.mkdir()
        with (directory / 'all_beam_results_NS2.pkl').open('wb') as f:
            pickle.dump(beams, f)
        v = ModelEvaluator.calculate_valid_paths_accuracy(directory, references, prods, [1, 2, 3, 4, 5], True)
        p = ModelEvaluator.calculate_processed_paths_accuracy(data_path=R / 'source/data', save_path=directory, products=prods, path_strings=references, starting_materials=None, eval_ds='n1', k_vals=[1, 2, 3, 4, 5], save_pickle=True, check_true_reacs=False, check_stock=True, force_rerun=True)
        assert PrimitiveUnpickler(io.BytesIO((directory / 'valid_paths_NS2n.pkl').read_bytes())).load() == expected_valid
        assert PrimitiveUnpickler(io.BytesIO((directory / 'processed_paths_NS2n_true_reacs=False_stock=True.pkl').read_bytes())).load() == expected_processed
        return {'valid': v, 'processed_stock': p}
    per_index = []
    for pos, s in enumerate(samples):
        old = json.loads((E / ('index-%03d' % pos) / 'scores.json').read_text())
        assert len(no_stock[pos]) == old['processed_counts'][0]
        assert ranks([no_stock[pos]], [refs[pos]])['exact_ranks'] == old['processed']['exact_ranks']
        assert ranks([no_stock[pos]], [refs[pos]])['permutation_ranks'] == old['processed']['permutation_ranks']
        row = {'index': s['index'], 'raw_count': len(raw[pos]), 'safe_count': len(safe[pos]), 'stage_counts': {name: len(paths[pos]) for name, paths in stages.items()}, 'stage_ranks': {name: ranks([paths[pos]], [refs[pos]]) for name, paths in stages.items()},
               'stock_decisions': [{'unique_rank_before_stock': rank, 'path': path, 'leaves': leaves, 'missing_stock_leaves': [x for x in leaves if x not in stock], 'retained': all(x in stock for x in leaves)} for rank, (path, leaves) in enumerate(unique[pos], 1)]}
        row['official'] = official(O / ('index-%03d' % pos), [safe[pos]], [products[pos]], [refs[pos]], [valid[pos]], [processed[pos]])
        per_index.append(row)
    aggregate = {'denominator': 3, 'raw_candidates': sum(map(len, raw)), 'safe_candidates': sum(map(len, safe)), 'stage_counts': {name: [len(x) for x in paths] for name, paths in stages.items()}, 'stage_ranks': {name: ranks(paths, refs) for name, paths in stages.items()}, 'official': official(O / 'aggregate', safe, products, refs, valid, processed)}
    save(O / 'scores.json', {'conditions': rec['conditions'], 'parse_errors': errors, 'per_index': per_index, 'aggregate': aggregate, 'warning': 'solved (correct) means nonempty candidate list after filters, not a reference match. Ranks are 1-based within each stage; null means no match. All aggregate accuracy denominators remain 3, including targets with zero survivors.'})
    after = {str(p): snapshot(p) for p in protected_dirs}
    assert after == before, 'Protected historical files or author source changed'
    assert sha(plan) == plan_before
    assert sha(stock_path) == n1['sha256'] and sha(dataset_path) == n1['reference_digest']['sha256']
    save(O / 'protected-input-snapshots.json', {'before': before, 'after': after, 'formal_plan_sha256_before': plan_before, 'formal_plan_sha256_after': sha(plan)})
    assert 'directmultistep.generate' not in sys.modules
    rec.update({'status': 'PASS_SAVED_CANDIDATE_STOCK_RESCORE', 'exit_code': 0, 'aggregate': aggregate, 'per_index': per_index, 'integrity': {'e1_unchanged': True, 'e2_unchanged': True, 'author_source_unchanged': True, 'formal_plan_unchanged': True, 'stock_and_dataset_hash_match_audit': True, 'official_pickle_equals_author_function_outputs': True, 'no_stock_control_matches_historical_scores': True}, 'parse_errors': errors})
except Exception as exc:
    rec.update({'status': 'BLOCKED', 'first_error': repr(exc), 'traceback': traceback.format_exc()})
    traceback.print_exc()
finally:
    rec['finished_utc'] = datetime.now(timezone.utc).isoformat()
    rec['output_artifacts'] = snapshot(O)
    save(O / 'receipt.json', rec)
    print(json.dumps(rec, indent=2), flush=True)
sys.exit(rec['exit_code'])
