import argparse, ast, hashlib, json, os, pickle, subprocess, sys, time, traceback
from pathlib import Path

R = Path('/mnt/d/LatentState-assets/directmultistep-reproduction')
O = R / 'preflight/run-e2-n1-indices012-beam5'
O.mkdir(exist_ok=True)
sys.path.insert(0, str(R / 'source/src'))
parser = argparse.ArgumentParser()
parser.add_argument('mode', choices=['run', 'offline'])
parser.add_argument('--stop-after', type=int)
args = parser.parse_args()

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p, value):
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=str))
    os.replace(tmp, p)

def snapshot(base):
    return {str(p.relative_to(base)): sha(p) for p in sorted(base.rglob('*')) if p.is_file()}

rec = {'started': time.time(), 'mode': args.mode, 'command': sys.argv, 'indices': [0, 1, 2], 'generated': [], 'skipped': [], 'exit_code': 1}
label = ('offline' if args.mode == 'offline' else 'run') + '-' + str(time.time_ns())
try:
    e1 = R / 'preflight/run-n1-first-beam5'
    e1_before = snapshot(e1)
    plan_before = sha(R / 'DirectMultiStep复现方案.md')
    manifest_path = O / 'manifest.json'
    artifacts = [R / 'downloads/explorer_xl.ckpt', R / 'preflight/official-data/n1_dataset_nperms=1_nsms=1.pkl', R / 'source/data/configs/dms_dictionary.yaml', R / 'source/src/directmultistep/utils/post_process.py', R / 'source/src/directmultistep/generation/eval.py', R / 'tools/run_e2.py']
    manifest = {'indices': [0, 1, 2], 'dataset': 'n1', 'model': 'explorer XL', 'beam': 5, 'device': 'cpu', 'seed': 42, 'threads': 4, 'starting_material': None, 'n_steps': None, 'check_stock': False, 'check_true_reacs': False, 'artifacts': {str(p): sha(p) for p in artifacts}, 'source_commit': subprocess.check_output(['git', '-C', str(R / 'source'), 'rev-parse', 'HEAD'], text=True).strip(), 'e1_snapshot': e1_before, 'formal_plan_sha256': plan_before}
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest, 'Frozen manifest changed'
    else:
        assert args.mode == 'run'
        save(manifest_path, manifest)
    data = pickle.load((R / 'preflight/official-data/n1_dataset_nperms=1_nsms=1.pkl').open('rb'))
    from directmultistep.utils.post_process import find_valid_paths, find_matching_paths, find_top_n_accuracy, process_path_single, canonicalize_path_string
    from directmultistep.generation.eval import ModelEvaluator

    def score(directory, raw, samples):
        directory.mkdir(exist_ok=True)
        safe = []
        parse_errors = []
        for i, beam in enumerate(raw):
            accepted = []
            for j, (text, value) in enumerate(beam):
                try:
                    ast.literal_eval(text)
                    accepted.append((text, value))
                except Exception as exc:
                    parse_errors.append({'index': samples[i]['index'], 'beam_rank': j + 1, 'error': repr(exc)})
            safe.append(accepted)
        refs = [canonicalize_path_string(s['reference_route']) for s in samples]
        products = [s['target'] for s in samples]
        valid = find_valid_paths(safe)
        processed = process_path_single(valid, products, None, None)
        pickle.dump(safe, (directory / 'all_beam_results_NS2.pkl').open('wb'))
        official_valid = ModelEvaluator.calculate_valid_paths_accuracy(directory, refs, products, [1, 2, 3, 4, 5], True)
        official_processed = ModelEvaluator.calculate_processed_paths_accuracy(R / 'source/data', directory, products, refs, None, 'n1', [1, 2, 3, 4, 5], True, False, False, True)
        assert pickle.load((directory / 'valid_paths_NS2n.pkl').open('rb')) == valid
        assert pickle.load((directory / 'processed_paths_NS2n_true_reacs=False_stock=False.pkl').open('rb')) == processed
        result = {'denominator': len(samples), 'parse_errors': parse_errors, 'raw_counts': [len(x) for x in raw], 'safe_counts': [len(x) for x in safe], 'valid_counts': [len(x) for x in valid], 'processed_counts': [len(x) for x in processed], 'official_valid': official_valid, 'official_processed_no_stock': official_processed}
        for name, paths in [('valid', valid), ('processed', processed)]:
            exact, perm = find_matching_paths(paths, refs)
            result[name] = {'exact_ranks': exact, 'permutation_ranks': perm, 'exact_counts': {str(k): sum(r is not None and r <= k for r in exact) for k in range(1, 6)}, 'permutation_counts': {str(k): sum(r is not None and r <= k for r in perm) for k in range(1, 6)}, 'exact_percent': find_top_n_accuracy(exact, [1, 2, 3, 4, 5]), 'permutation_percent': find_top_n_accuracy(perm, [1, 2, 3, 4, 5])}
        save(directory / 'scores.json', result)
        return result

    model = None
    if args.mode == 'run':
        for index in [0, 1, 2]:
            directory = O / ('index-%03d' % index)
            directory.mkdir(exist_ok=True)
            done = directory / 'complete.json'
            if done.exists():
                complete = json.loads(done.read_text())
                assert all(sha(directory / name) == digest for name, digest in complete['hashes'].items())
                rec['skipped'].append(index)
                print('SKIP verified completed index', index, flush=True)
                continue
            sample = {'dataset': 'n1', 'index': index, 'target': data[0][index], 'reference_starting_material_not_given': data[1][index], 'reference_route': data[2][index], 'reference_steps_not_given': data[3][index]}
            save(directory / 'input-reference.json', sample)
            raw_path = directory / 'raw-candidates-with-scores.json'
            if raw_path.exists():
                raw = json.loads(raw_path.read_text())
                seconds = None
                print('RECOVER raw candidates without regeneration', index, flush=True)
            else:
                if model is None:
                    import torch
                    from directmultistep.generate import load_model, create_beam_search, prepare_input_tensors
                    from directmultistep.utils.dataset import RoutesProcessing
                    assert torch.__version__.split('+')[0] == '2.3.0'
                    torch.set_num_threads(4)
                    model = load_model('explorer XL', R / 'downloads')
                    assert str(next(model.parameters()).device) == 'cpu'
                    pl, sl, beam = create_beam_search(model, 5, R / 'source/data/configs/dms_dictionary.yaml')
                torch.manual_seed(42)
                src, steps, prefix = prepare_input_tensors(sample['target'], None, None, RoutesProcessing(metadata_path=R / 'source/data/configs/dms_dictionary.yaml'), pl, sl)
                save(directory / 'input-tensors.json', {'src': src.tolist(), 'steps': None, 'prefix': prefix.tolist()})
                started = time.time()
                with torch.inference_mode():
                    raw = beam.decode(src_BC=src, steps_B1=None, path_start_BL=prefix)
                seconds = time.time() - started
                save(raw_path, raw)
                rec['generated'].append(index)
            assert len(raw) == 1 and len(raw[0]) == 5
            score(directory, raw, [sample])
            save(done, {'index': index, 'generation_seconds': seconds, 'hashes': {name: sha(directory / name) for name in ['input-reference.json', 'raw-candidates-with-scores.json', 'scores.json']}})
            print('COMPLETE index', index, 'seconds', seconds, flush=True)
            if args.stop_after and len(rec['generated']) >= args.stop_after:
                rec['intentional_checkpoint_boundary'] = True
                break
    else:
        raw, samples, previous = [], [], []
        for index in [0, 1, 2]:
            directory = O / ('index-%03d' % index)
            complete = json.loads((directory / 'complete.json').read_text())
            assert all(sha(directory / name) == digest for name, digest in complete['hashes'].items())
            raw.extend(json.loads((directory / 'raw-candidates-with-scores.json').read_text()))
            samples.append(json.loads((directory / 'input-reference.json').read_text()))
            previous.append(json.loads((directory / 'scores.json').read_text()))
        offline = O / ('offline-' + str(time.time_ns()))
        offline.mkdir()
        for pos, index in enumerate([0, 1, 2]):
            recalculated = score(offline / ('index-%03d' % index), [raw[pos]], [samples[pos]])
            assert recalculated == previous[pos], 'Offline per-index mismatch'
        aggregate = score(offline / 'aggregate', raw, samples)
        rec.update({'offline_directory': str(offline), 'per_index_scores_identical': True, 'aggregate': aggregate, 'generation_calls': 0})
    assert snapshot(e1) == e1_before, 'E1 changed'
    assert sha(R / 'DirectMultiStep复现方案.md') == plan_before, 'Formal plan changed'
    rec.update({'status': 'PASS', 'exit_code': 0, 'e1_unchanged': True, 'formal_plan_unchanged': True})
except Exception as exc:
    rec.update({'status': 'BLOCKED', 'first_error': repr(exc), 'traceback': traceback.format_exc(), 'exit_code': 1})
    traceback.print_exc()
finally:
    rec['finished'] = time.time()
    save(O / (label + '.json'), rec)
    if rec['exit_code']:
        first = O / 'first-error.json'
        if not first.exists():
            save(first, rec)
    print(json.dumps(rec, indent=2), flush=True)
sys.exit(rec['exit_code'])
