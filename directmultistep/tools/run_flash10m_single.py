import argparse
import ast
import hashlib
import importlib.metadata
import io
import json
import os
import pickle
import platform
import random
import re
import resource
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

R = Path('/mnt/d/LatentState-assets/directmultistep-reproduction')
O = R / 'preflight/flash10m-n1-index0-beam5-20261127-engineering-03'
os.environ['GIT_OPTIONAL_LOCKS'] = '0'
from audit_flash_source_equivalence import verify_tracked
parser = argparse.ArgumentParser()
parser.add_argument('mode', choices=['acquire', 'infer'])
args = parser.parse_args()
sys.path.insert(0, str(R / 'source/src'))

def now():
    return datetime.now(timezone.utc).isoformat()

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding='utf-8')

def snapshot(p):
    return {str(f.relative_to(p)): sha(f) for f in sorted(p.rglob('*')) if f.is_file() and '__pycache__' not in f.parts}

class PrimitiveUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError('Global objects forbidden')
    def persistent_load(self, pid):
        raise pickle.UnpicklingError('Persistent IDs forbidden')

def primitive(p):
    return PrimitiveUnpickler(io.BytesIO(p.read_bytes())).load()

if args.mode == 'acquire':
    O.mkdir()
else:
    assert O.is_dir()
rec = {'mode': args.mode, 'started_utc': now(), 'output_directory': str(O), 'argv': sys.argv,
       'exit_code': 1, 'generation_calls': 0, 'formal_numerical_gate': 'BLOCKED',
       'limitations': ['Engineering single sample only, not published-equivalent evaluation.',
                      'Checkpoint-to-publication epoch/conditions identity is not established.',
                      'Beam5, denominator1; formal evaluation requires frozen beam50 and protocol.',
                      'Flash uses true step count; prior Explorer XL has no step input. No cross-model numerical comparison.']}
phase = 'initialization'
try:
    protected = [R / 'preflight/run-n1-first-beam5', R / 'preflight/run-e2-n1-indices012-beam5', R / 'source/src']
    plan = R / 'DirectMultiStep复现方案.md'
    before = {str(p): snapshot(p) for p in protected}
    plan_before = sha(plan)
    git = lambda *a: subprocess.check_output(['git', '-C', str(R / 'source'), *a], text=True).strip()
    rec['source_commit'] = git('rev-parse', 'HEAD')
    rec['source_status_before'] = git('status', '--porcelain')
    assert rec['source_commit'] == '95608cd266ebe85303a44e44808644a0f9e3380e'
    equivalence = verify_tracked()
    save(O / (args.mode + '-source-equivalence-before.json'), equivalence)
    assert equivalence['pass'], 'Substantive tracked difference or commit/index mismatch'
    rec['source_dirty_waiver'] = {'reason': 'All tracked files independently compared to fixed commit blobs; only CRLF/LF differences permitted, no substantive or index differences.',
        'audit': str(R / 'receipts/20261127-flash-source-equivalence.json'),
        'tracked_count': equivalence['tracked_count'], 'exact_bytes_count': equivalence['exact_bytes_count'], 'eol_only_count': equivalence['eol_only_count']}
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    import numpy as np
    from directmultistep.model import ModelFactory
    assert torch.__version__ == '2.3.0+cpu'
    torch.set_num_threads(4)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    rec['environment'] = {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
        'torch': torch.__version__, 'cuda_available': torch.cuda.is_available(), 'threads': torch.get_num_threads(),
        'cpu_count': os.cpu_count(), 'torch_build': torch.__config__.show(),
        'packages': {name: importlib.metadata.version(name) for name in ['numpy', 'pandas', 'lightning', 'pyyaml', 'rdkit', 'torchmetrics']},
        'variables': {k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'TMPDIR', 'XDG_CACHE_HOME', 'PYTHONDONTWRITEBYTECODE', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']},
        'disk_free_bytes_before': shutil.disk_usage(R).free,
        'meminfo_before': Path('/proc/meminfo').read_text(), 'cpuinfo': Path('/proc/cpuinfo').read_text()}
    ckpt = O / 'flash.ckpt'
    if args.mode == 'acquire':
        phase = 'official_download'
        script = R / 'source/download_files.sh'
        text = script.read_text()
        base = re.search(r'CKPT_URL="([^"]+)"', text).group(1)
        assert 'curl -o data/checkpoints/flash.ckpt ${CKPT_URL}/flash.ckpt' in text
        url = base + '/flash.ckpt'
        assert url == 'https://files.batistalab.com/DirectMultiStep/ckpts/flash.ckpt'
        provenance = {'source_script': str(script), 'source_script_sha256': sha(script), 'url': url,
            'expected_bytes_from_prior_evidence': 39498716, 'started_utc': now(),
            'hash_scope': 'Locally computed SHA256 for provenance/integrity; NOT an official published checksum.'}
        save(O / 'download-provenance.json', provenance)
        diagnostic = R / 'preflight/flash10m-n1-index0-beam5-20261127-engineering-02/network-diagnostic.json'
        provenance['bounded_client_change'] = {'evidence': str(diagnostic), 'sha256': sha(diagnostic),
            'reason': 'Python urllib HEAD returned403; one HEAD per Windows/WSL curl succeeded200 with exact length. Use official downloader curl client, one GET only.'}
        assert not ckpt.exists()
        command = ['curl', '--fail', '--silent', '--show-error', '--connect-timeout', '20', '--max-time', '180', '--retry', '0',
            '--max-filesize', '39498716', '--dump-header', str(O / 'download-get-headers.txt'), '--output', str(ckpt),
            '--write-out', '%{http_code} %{size_download} %{url_effective}', url]
        response = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=190)
        provenance['get'] = {'argv': command, 'exit_code': response.returncode,
            'stdout': response.stdout.decode(), 'stderr': response.stderr.decode(), 'finished_utc': now()}
        save(O / 'download-provenance.json', provenance)
        assert response.returncode == 0, 'curl acquisition failed; no retries'
        assert response.stdout.decode().startswith('200 ')
        total = ckpt.stat().st_size
        assert total == 39498716
        provenance.update({'actual_bytes': total, 'sha256': sha(ckpt), 'finished_utc': now(), 'exact_length_pass': True})
        with zipfile.ZipFile(ckpt) as archive:
            bad = archive.testzip()
            assert bad is None
            provenance['zip_integrity'] = {'bad_member': bad, 'members': len(archive.infolist()), 'crc_pass': True}
        save(O / 'download-provenance.json', provenance)
    else:
        provenance = json.loads((O / 'download-provenance.json').read_text())
        assert ckpt.stat().st_size == provenance['actual_bytes'] == 39498716
        assert sha(ckpt) == provenance['sha256']
        assert json.loads((O / 'acquire-receipt.json').read_text())['exit_code'] == 0
    phase = 'weights_only_and_strict_load'
    state = torch.load(ckpt, map_location='cpu', weights_only=True)
    assert isinstance(state, dict) and state and all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items())
    layers = {part: sorted({int(k.split('.')[2]) for k in state if k.startswith(part + '.layers.')}) for part in ['encoder', 'decoder']}
    assert layers == {'encoder': list(range(6)), 'decoder': list(range(6))}
    factory = ModelFactory.from_preset('flash_10M', device='cpu', compile_model=False)
    assert factory.config.encoder.include_steps and factory.config.encoder.n_layers == factory.config.decoder.n_layers == 6
    model = factory.create_model()
    expected = model.state_dict()
    tensor_audit = {'load': 'torch.load(map_location=cpu, weights_only=True)', 'layers': layers,
        'preset': 'flash_10M', 'preset_sha256': sha(R / 'source/src/directmultistep/model/default_configs/flash_10M.yaml'),
        'key_count': len(state), 'keys_exact': set(state) == set(expected),
        'tensor_schema': {k: {'shape': list(v.shape), 'dtype': str(v.dtype), 'finite': bool(torch.isfinite(v).all())} for k, v in state.items()}}
    assert tensor_audit['keys_exact'] and all(v['finite'] for v in tensor_audit['tensor_schema'].values())
    assert all(state[k].shape == expected[k].shape and state[k].dtype == expected[k].dtype for k in expected)
    result = model.load_state_dict(state, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    model.eval()
    assert all(p.device.type == 'cpu' for p in model.parameters())
    tensor_audit.update({'strict': True, 'missing_keys': result.missing_keys, 'unexpected_keys': result.unexpected_keys,
        'parameters': sum(p.numel() for p in model.parameters()), 'checkpoint_sha256': sha(ckpt), 'device': 'cpu', 'status': 'PASS'})
    save(O / (args.mode + '-tensor-audit.json'), tensor_audit)
    rec['tensor_audit'] = {k: v for k, v in tensor_audit.items() if k != 'tensor_schema'}
    if args.mode == 'infer':
        phase = 'input_and_stock_verification'
        from directmultistep.generate import prepare_input_tensors, create_beam_search, validate_model_constraints
        from directmultistep.utils.dataset import RoutesProcessing
        from directmultistep.utils.io import load_commercial_stock
        from directmultistep.utils.post_process import (find_valid_paths, canonicalize_path_string, canonicalize_paths,
            remove_repetitions_within_beam_result, find_paths_with_commercial_sm,
            find_paths_with_correct_product_and_reactants, process_path_single, find_matching_paths, find_top_n_accuracy)
        from directmultistep.generation.eval import ModelEvaluator
        stock_audit = json.loads((R / 'receipts/20261126-official-stock-audit.json').read_text())
        n1 = next(x for x in stock_audit['datasets'] if x['dataset'] == 'n1')
        ds, sp = Path(n1['reference_path']), Path(n1['stock_path'])
        assert sha(ds) == n1['reference_digest']['sha256'] and sha(sp) == n1['sha256']
        data = primitive(ds)
        assert isinstance(data, tuple) and len(data) == 4 and all(len(x) == 10000 for x in data)
        sample = {'dataset': 'n1', 'index': 0, 'target': data[0][0], 'reference_starting_material_not_given': data[1][0],
                  'reference_route': data[2][0], 'reference_steps_given': data[3][0]}
        assert isinstance(sample['reference_steps_given'], int)
        ast.literal_eval(sample['reference_route'])
        save(O / 'input-reference.json', sample)
        conditions = {'dataset': 'n1', 'index': 0, 'seed': 42, 'beam': 5, 'device': 'cpu', 'threads': 4,
            'model': 'flash', 'preset': 'flash_10M', 'n_steps': sample['reference_steps_given'], 'starting_material': None,
            'check_true_reacs': False, 'check_stock': True, 'stock_path': str(sp), 'stock_sha256': sha(sp),
            'dataset_sha256': sha(ds), 'denominator': 1, 'conditioning': 'target + true reference step count; no starting material'}
        rec['conditions'] = conditions
        artifacts = [ds, sp, Path(__file__), R / 'tools/run_e2.py', R / 'tools/rescore_e2_stock.py', R / 'source/data/configs/dms_dictionary.yaml']
        save(O / 'manifest.json', {'conditions': conditions, 'source_commit': rec['source_commit'], 'artifacts': {str(p): {'sha256': sha(p), 'bytes': p.stat().st_size} for p in artifacts}, 'checkpoint_sha256': sha(ckpt)})
        stock = load_commercial_stock(sp)
        assert len(stock) == n1['canonical_unique'] == 13432
        validate_model_constraints('flash', sample['reference_steps_given'], None)
        pl, sl, beam = create_beam_search(model, 5, R / 'source/data/configs/dms_dictionary.yaml')
        src, steps, prefix = prepare_input_tensors(sample['target'], sample['reference_steps_given'], None,
            RoutesProcessing(metadata_path=R / 'source/data/configs/dms_dictionary.yaml'), pl, sl)
        save(O / 'input-tensors.json', {'src': src.tolist(), 'steps': steps.tolist(), 'prefix': prefix.tolist()})
        phase = 'single_cpu_decode'
        assert not (O / 'generation-started.json').exists(), 'Never repeat inference in this directory'
        save(O / 'generation-started.json', {'utc': now(), 'calls_authorized': 1})
        torch.manual_seed(42)
        start = time.monotonic()
        rec['generation_calls'] = 1
        with torch.inference_mode():
            raw = beam.decode(src_BC=src, steps_B1=steps, path_start_BL=prefix)
        rec['generation_seconds'] = time.monotonic() - start
        save(O / 'raw-candidates-with-scores.json', raw)
        assert len(raw) == 1 and len(raw[0]) == 5
        phase = 'author_postprocessing_and_evaluation'
        safe, errors = [[]], []
        for rank, (text, value) in enumerate(raw[0], 1):
            try:
                ast.literal_eval(text)
                safe[0].append((text, value))
            except Exception as exc:
                errors.append({'raw_rank': rank, 'error': repr(exc)})
        save(O / 'safe-parse-filter.json', {'safe': safe, 'parse_errors': errors})
        products = [sample['target']]
        refs = [canonicalize_path_string(sample['reference_route'])]
        save(O / 'canonical-reference.json', refs)
        valid = find_valid_paths(safe)
        canonical = canonicalize_paths(valid)
        unique = remove_repetitions_within_beam_result(canonical)
        available = find_paths_with_commercial_sm(unique, stock)
        processed = find_paths_with_correct_product_and_reactants(available, products, None)
        assert processed == process_path_single(valid, products, None, stock)
        stages = {'valid': valid, 'canonicalized': canonical, 'unique_before_stock': unique,
                  'available_after_stock': available, 'processed_stock': processed}
        save(O / 'candidate-stages.json', stages)
        save(O / 'stock-decisions.json', [{'unique_rank': i, 'path': path, 'leaves': leaves,
            'missing_leaves': [x for x in leaves if x not in stock], 'retained': all(x in stock for x in leaves)}
            for i, (path, leaves) in enumerate(unique[0], 1)])
        def ranks(paths):
            exact, perm = find_matching_paths(paths, refs)
            return {'exact_ranks': exact, 'permutation_ranks': perm, 'denominator': 1,
                'exact_counts': {str(k): sum(x is not None and x <= k for x in exact) for k in range(1, 6)},
                'permutation_counts': {str(k): sum(x is not None and x <= k for x in perm) for k in range(1, 6)},
                'exact_percent': find_top_n_accuracy(exact, [1, 2, 3, 4, 5]),
                'permutation_percent': find_top_n_accuracy(perm, [1, 2, 3, 4, 5])}
        official = O / 'author-evaluation'
        official.mkdir()
        with (official / 'all_beam_results_NS2.pkl').open('wb') as f:
            pickle.dump(safe, f)
        v = ModelEvaluator.calculate_valid_paths_accuracy(official, refs, products, [1, 2, 3, 4, 5], True)
        p = ModelEvaluator.calculate_processed_paths_accuracy(data_path=R / 'source/data', save_path=official,
            products=products, path_strings=refs, starting_materials=None, eval_ds='n1', k_vals=[1, 2, 3, 4, 5],
            save_pickle=True, check_true_reacs=False, check_stock=True, force_rerun=True)
        assert primitive(official / 'valid_paths_NS2n.pkl') == valid
        assert primitive(official / 'processed_paths_NS2n_true_reacs=False_stock=True.pkl') == processed
        scores = {'conditions': conditions, 'raw_count': len(raw[0]), 'safe_count': len(safe[0]), 'parse_errors': errors,
            'stage_counts': {name: [len(b) for b in paths] for name, paths in stages.items()},
            'stage_ranks': {name: ranks(paths) for name, paths in stages.items()}, 'official': {'valid': v, 'processed_stock': p},
            'rank_note': '1-based within each stage; null means unmatched; solved(correct) is nonempty survivors, not reference match.'}
        save(O / 'scores.json', scores)
        rec['scores'] = scores
    phase = 'integrity_finalization'
    after = {str(p): snapshot(p) for p in protected}
    assert before == after and sha(plan) == plan_before
    rec['source_status_after'] = git('status', '--porcelain')
    assert rec['source_status_after'] == rec['source_status_before']
    final_equivalence = verify_tracked()
    save(O / (args.mode + '-source-equivalence-after.json'), final_equivalence)
    assert final_equivalence == equivalence
    save(O / (args.mode + '-protected-snapshots.json'), {'before': before, 'after': after, 'plan_sha256_before': plan_before, 'plan_sha256_after': sha(plan)})
    rec.update({'status': 'PASS_ENGINEERING_' + args.mode.upper(), 'exit_code': 0, 'protected_assets_unchanged': True})
except Exception as exc:
    rec.update({'status': 'BLOCKED', 'failed_phase': phase, 'first_error': repr(exc), 'traceback': traceback.format_exc()})
    traceback.print_exc()
    if not (O / 'first-error.json').exists():
        save(O / 'first-error.json', rec)
finally:
    rec['finished_utc'] = now()
    rec['resource_usage'] = dict(zip(['user_seconds', 'system_seconds', 'max_rss_kib'], resource.getrusage(resource.RUSAGE_SELF)[:3]))
    rec['disk_free_bytes_after'] = shutil.disk_usage(R).free
    rec['output_artifacts'] = snapshot(O)
    save(O / (args.mode + '-receipt.json'), rec)
    print(json.dumps(rec, indent=2, ensure_ascii=False, default=str), flush=True)
sys.exit(rec['exit_code'])
