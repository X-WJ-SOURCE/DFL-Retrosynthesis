import ast
import hashlib
import importlib.metadata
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
OLD = R / 'preflight/flash10m-n1-index0-beam5-20261127-engineering-03'
RECEIPT = R / 'receipts/20261128-flash-offline-replay-audit.json'
os.environ.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', GIT_OPTIONAL_LOCKS='0')
sys.path.insert(0, str(R / 'source/src'))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p, value):
    with p.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)

def load(p):
    return json.loads(p.read_text())

def snap(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p.suffix != '.ckpt' and '__pycache__' not in p.parts}

class PrimitiveUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError('Globals forbidden')
    def persistent_load(self, pid):
        raise pickle.UnpicklingError('Persistent IDs forbidden')

def primitive(p):
    return PrimitiveUnpickler(io.BytesIO(p.read_bytes())).load()

def normalized(value):
    return json.loads(json.dumps(value))

if len(sys.argv) > 1 and sys.argv[1] == '--worker':
    out = Path(sys.argv[2])
    def guard(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes)):
            path = os.fsdecode(args[0])
            if path.endswith(('.ckpt', '.pt', '.pth')):
                raise RuntimeError('Weight access prohibited: ' + path)
        if event in ('socket.connect', 'socket.getaddrinfo'):
            raise RuntimeError('Network prohibited')
    sys.addaudithook(guard)
    import torch
    def forbidden(*args, **kwargs):
        raise RuntimeError('Model loading/generation prohibited in offline replay')
    torch.load = forbidden
    from directmultistep.generation.eval import ModelEvaluator
    from directmultistep.generation.tensor_gen import BeamSearchOptimized
    BeamSearchOptimized.decode = forbidden
    from directmultistep.utils.io import load_commercial_stock
    from directmultistep.utils.post_process import (find_valid_paths, canonicalize_path_string,
        canonicalize_paths, remove_repetitions_within_beam_result, find_paths_with_commercial_sm,
        find_paths_with_correct_product_and_reactants, process_path_single, find_matching_paths,
        find_top_n_accuracy)
    from audit_flash_source_equivalence import verify_tracked
    source = verify_tracked()
    save(out / 'source-equivalence.json', source)
    assert source['pass']
    raw = load(OLD / 'raw-candidates-with-scores.json')
    sample = load(OLD / 'input-reference.json')
    stock_path = R / 'source/data/paroutes/n1-stock.txt'
    assert sha(stock_path) == 'b8641e2028846d995953b30f7acd36e7521d0301159518d172497340a0bfb115'
    stock_audit = load(R / 'receipts/20261126-official-stock-audit.json')
    n1 = next(x for x in stock_audit['datasets'] if x['dataset'] == 'n1')
    ds = Path(n1['reference_path'])
    assert sha(ds) == n1['reference_digest']['sha256']
    data = primitive(ds)
    assert len(data) == 4 and all(len(x) == 10000 for x in data)
    assert [sample['target'], sample['reference_starting_material_not_given'], sample['reference_route'],
            sample['reference_steps_given']] == [x[0] for x in data]
    assert len(raw) == 1 and len(raw[0]) == 5
    safe, errors = [[]], []
    for rank, (text, score) in enumerate(raw[0], 1):
        try:
            ast.literal_eval(text)
            safe[0].append([text, score])
        except Exception as exc:
            errors.append({'raw_rank': rank, 'error': repr(exc)})
    save(out / 'safe-parse-filter.json', {'safe': safe, 'parse_errors': errors})
    # The unmodified author valid function catches the malformed raw candidates itself.
    valid = find_valid_paths(raw)
    assert valid == find_valid_paths(safe)
    canonical = canonicalize_paths(valid)
    unique = remove_repetitions_within_beam_result(canonical)
    stock = load_commercial_stock(stock_path)
    assert len(stock) == 13432
    available = find_paths_with_commercial_sm(unique, stock)
    products = [sample['target']]
    processed = find_paths_with_correct_product_and_reactants(available, products, None)
    assert processed == process_path_single(valid, products, None, stock)
    stages = {'valid': valid, 'canonicalized': canonical, 'unique_before_stock': unique,
              'available_after_stock': available, 'processed_stock': processed}
    save(out / 'candidate-stages.json', stages)
    decisions = [{'unique_rank': i, 'path': path, 'leaves': leaves,
                  'missing_leaves': [x for x in leaves if x not in stock],
                  'retained': all(x in stock for x in leaves)}
                 for i, (path, leaves) in enumerate(unique[0], 1)]
    save(out / 'stock-decisions.json', decisions)
    refs = [canonicalize_path_string(sample['reference_route'])]
    save(out / 'canonical-reference.json', refs)
    def ranks(paths):
        exact, perm = find_matching_paths(paths, refs)
        return {'exact_ranks': exact, 'permutation_ranks': perm, 'denominator': 1,
                'exact_counts': {str(k): sum(x is not None and x <= k for x in exact) for k in range(1, 6)},
                'permutation_counts': {str(k): sum(x is not None and x <= k for x in perm) for k in range(1, 6)},
                'exact_percent': find_top_n_accuracy(exact, [1, 2, 3, 4, 5]),
                'permutation_percent': find_top_n_accuracy(perm, [1, 2, 3, 4, 5])}
    official = out / 'author-evaluation'
    official.mkdir()
    # Author evaluator accepts pickles, not JSON: create a fresh pickle from RAW JSON, never cached scores.
    with (official / 'all_beam_results_NS2.pkl').open('xb') as f:
        pickle.dump(raw, f)
    v = ModelEvaluator.calculate_valid_paths_accuracy(official, refs, products, [1, 2, 3, 4, 5], True)
    p = ModelEvaluator.calculate_processed_paths_accuracy(R / 'source/data', official, products, refs,
        None, 'n1', [1, 2, 3, 4, 5], True, False, True, True)
    assert normalized(primitive(official / 'valid_paths_NS2n.pkl')) == normalized(valid)
    assert normalized(primitive(official / 'processed_paths_NS2n_true_reacs=False_stock=True.pkl')) == normalized(processed)
    recomputed = {'raw_count': len(raw[0]), 'safe_count': len(safe[0]), 'parse_errors': errors,
                  'stage_counts': {k: [len(b) for b in val] for k, val in stages.items()},
                  'stage_ranks': {k: ranks(val) for k, val in stages.items()},
                  'official': {'valid': v, 'processed_stock': p}}
    save(out / 'scores.json', recomputed)
    # Only now read first-run outputs, solely as independent comparison targets.
    comparisons = []
    def compare(a, b, path):
        a, b = normalized(a), normalized(b)
        if isinstance(a, dict) and isinstance(b, dict):
            assert a.keys() == b.keys(), path
            for key in a:
                compare(a[key], b[key], path + '/' + key)
        elif isinstance(a, list) and isinstance(b, list):
            comparisons.append({'path': path + '/length', 'equal': len(a) == len(b), 'new': len(a), 'first': len(b)})
            for i in range(max(len(a), len(b))):
                compare(a[i] if i < len(a) else None, b[i] if i < len(b) else None, path + '/' + str(i))
        else:
            comparisons.append({'path': path, 'equal': a == b, 'new': a, 'first': b})
    first = load(OLD / 'scores.json')
    for key, value in recomputed.items():
        compare(value, first[key], 'scores/' + key)
    for name, value in [('candidate-stages.json', stages), ('stock-decisions.json', decisions),
                        ('canonical-reference.json', refs), ('safe-parse-filter.json', {'safe': safe, 'parse_errors': errors})]:
        compare(value, load(OLD / name), name)
    save(out / 'itemwise-consistency.json', {'checks': len(comparisons),
        'equal': sum(x['equal'] for x in comparisons), 'mismatches': [x for x in comparisons if not x['equal']],
        'items': comparisons})
    assert all(x['equal'] for x in comparisons)
    save(out / 'worker-result.json', {'status': 'PASS_OFFLINE_REPLAY', 'pid': os.getpid(), 'parent_pid': os.getppid(),
        'denominator': 1, 'generation_calls': 0, 'weight_load_calls': 0, 'training_calls': 0,
        'network_calls': 0, 'runtime_guards': ['weight file access denied', 'torch.load denied', 'beam decode denied', 'socket connect/DNS denied'],
        'stock_unique': len(stock), 'counts': recomputed['stage_counts'], 'itemwise_checks': len(comparisons),
        'mismatches': 0, 'environment': {'executable': sys.executable, 'python': sys.version,
        'packages': {x: importlib.metadata.version(x) for x in ['torch', 'rdkit', 'numpy', 'pandas', 'lightning', 'pyyaml']}}})
    sys.exit(0)

assert not RECEIPT.exists(), 'Do not overwrite audit receipt'
out = R / ('preflight/flash-offline-replay-20261128-' + str(time.time_ns()))
out.mkdir()
plan = R / 'DirectMultiStep复现方案.md'
before = {'old_run': snap(OLD), 'source': snap(R / 'source/src'), 'plan_sha256': sha(plan)}
inputs = [OLD / name for name in ['raw-candidates-with-scores.json', 'input-reference.json', 'scores.json',
    'candidate-stages.json', 'stock-decisions.json', 'safe-parse-filter.json', 'canonical-reference.json', 'completion-summary.json']]
inputs += [R / 'source/data/paroutes/n1-stock.txt', R / 'receipts/20261126-official-stock-audit.json',
           R / 'receipts/20261126-tables3-4-transcription.json', R / 'paper/tables3-4.png', Path(__file__), plan]
command = [sys.executable, '-B', str(Path(__file__)), '--worker', str(out)]
started = datetime.now(timezone.utc).isoformat()
with (out / 'stdout.log').open('xb') as stdout, (out / 'stderr.log').open('xb') as stderr:
    result = subprocess.run(command, stdout=stdout, stderr=stderr, timeout=180)
(out / 'exitcode.txt').write_text(str(result.returncode) + '\n')
after = {'old_run': snap(OLD), 'source': snap(R / 'source/src'), 'plan_sha256': sha(plan)}
save(out / 'protected-integrity.json', {'before': before, 'after': after, 'unchanged': before == after,
     'excluded': 'Checkpoint files not opened or hashed; existing .ckpt untouched by this workflow. Bytecode excluded; -B enabled.'})
report = {'status': 'PASS_OFFLINE_REPLAY' if result.returncode == 0 and before == after else 'FAILED',
    'started_utc': started, 'finished_utc': datetime.now(timezone.utc).isoformat(), 'output_directory': str(out),
    'command': command, 'exit_code': result.returncode, 'independent_worker': True, 'parent_pid': os.getpid(),
    'protected_assets_unchanged': before == after,
    'input_hashes': {str(p): {'sha256': sha(p), 'bytes': p.stat().st_size} for p in inputs},
    'result': load(out / 'worker-result.json') if (out / 'worker-result.json').exists() else None,
    'interface_details': ['No offline mode exists in run_flash10m_single.py (only acquire/infer; both load weights). New separate adapter invokes unmodified author functions.',
        'Author static evaluator reads all_beam_results_NS2.pkl, not JSON. Fresh raw JSON is serialized to a NEW pickle in the NEW output directory.',
        'Author find_valid_paths receives all 5 RAW candidates and catches malformed strings itself; safe literal parsing is separately recorded and checked for equivalence.',
        'Valid already canonicalizes route and leaves. Explicit canonicalize_paths is the author repeated normalization stage, not a new algorithm.',
        'No score sorting; original beam order preserved. Rank is 1-based within each filtered stage.'],
    'protocol_audit': {
        'status': 'SOURCE_BRANCH_RESOLVED_PUBLICATION_CHECKPOINT_IDENTITY_UNRESOLVED',
        'table_visual_recheck': {'source': 'paper/tables3-4.png, published page3906', 'scope': 'Only Flash10M Steps=yes SM(train)=yes SM(gen)=no row independently checked',
            'k': [1, 2, 3, 4, 5, 10], 'n1': [0.32, 0.39, 0.42, 0.44, 0.45, 0.47],
            'n5': [0.30, 0.36, 0.39, 0.40, 0.41, 0.43], 'denominator_each': 10000, 'matches_existing_transcription': True},
        'fixed_source': '95608cd266ebe85303a44e44808644a0f9e3380e',
        'paper_figures_branch': 'use-examples/paper-figures.py:95 flash_10M epoch=46 b50_nosm_st; not proof flash.ckpt equals epoch46 publication checkpoint',
        'analysis_branch': 'analysis/paper/linear_vs_convergent.py:44-50,94-100: nosm => true_reacs=False, stock=True; processed_paths_NS2n_true_reacs=False_stock=True.pkl',
        'metric': 'RouteAnalyzer uses second result of find_matching_paths (permutation); exact is first result, separately retain both. Figure source linkage does not independently prove original table was computed by this exact version.',
        'step_source': 'io.py loads fourth PKL list n_steps_list; RoutesDataset.get_generation_no_sm uses step_lengths[index]; generate.prepare_input_tensors takes explicit n_steps. This case uses reference fourth field8, not predicted steps or 2-8 search.',
        'filters': 'valid canonicalizes; normalize; permutation-dedup retaining first representation; all canonical leaves in official n1 stock; canonical target equality; no designated starting-material filter when check_true_reacs=False.',
        'generate_caveat': 'generate_routes uses commercial_stock=None, returns filtered routes only and discards raw scores; not sufficient as formal stock-filtered scoring entry point.',
        'eval_caveats': ['calculate_processed_paths_accuracy default check_true_reacs=True must be overridden False for nosm.',
            'calculate_top_k_accuracy forwards ec.use_sm rather than its check_true_reacs parameter.',
            'EvalConfig directly permits only n1_50/n1_500/n5_50/n5_500/pharma, not full10000; load_dataset_nosm omits starting_materials key although load_eval_dataset indexes it. Explicit separate adapter required, not silent author edit.',
            'solved(correct)=1 is survivor existence, not reference-route success; permutation and exact must not be conflated.'],
        'differences': ['Current beam5 denominator1 vs publication beam50 denominator10000 for each n1/n5.',
            'CPU isolated torch2.3.0 environment vs publication GPU runtime; timing not comparable.',
            'Official flash.ckpt local hash/6x6 strict load confirms public engineering artifact only; epoch46, training conditions and table identity not independently established.',
            'Full training split/provenance remains blocked per approved plan; no formal numerical error computed.'],
        'minimal_next_step_not_started': {'value': 'One fixed n1 index0 beam50 can test decoding/resource and postprocessing evidence capture; cannot estimate full-set accuracy, release publication identity gate, or justify training/full evaluation.',
            'conditions': 'Only after separate explicit approval: same existing checkpoint/preset, CPU4 threads, seed42, true steps8, no SM, official n1 stock, both metrics, fresh directory, all raw50 scores and stage outputs; no retry/cherry-pick.',
            'hard_caps_proposed': {'samples': 1, 'beam': 50, 'generation_calls': 1, 'max_output_tokens': 1074,
                'wall_seconds': 1800, 'peak_rss_gib': 8, 'new_output_disk_mib': 256,
                'weight_downloads': 0, 'training_calls': 0, 'paid_resources': 0},
            'resource_limit_implementation': 'Future runner must enforce timeout and monitor/stop RSS and output size; these are proposed caps, not measured guarantees. Beam5 runtime137.299s does not guarantee beam50 linear scaling.',
            'stop_rule': 'Abort at first exception or any cap; retain partial artifacts/exit code, denominator1 and failure status; do not fall back to another sample or silently rerun.'}},
    'failures_and_limits': ['No new generation/training/download/weight loading authorized or attempted.',
        'Two original truncated candidates at raw ranks3,4 remain invalid, not removed from sample denominator.',
        'Single saved run consistency is not stochastic reproducibility, crash recovery, reaction feasibility validation, or paper numerical replication.']}
report['output_hashes'] = {str(out / k): v for k, v in snap(out).items()}
save(RECEIPT, report)
print(json.dumps({'receipt': str(RECEIPT), 'output_directory': str(out), 'status': report['status'],
                  'exit_code': result.returncode, 'result': report['result']}, ensure_ascii=False, indent=2))
sys.exit(0 if report['status'] == 'PASS_OFFLINE_REPLAY' else 1)
