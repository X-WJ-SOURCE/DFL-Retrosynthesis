import ast
import concurrent.futures
import datetime
import hashlib
import io
import json
import pickle
import random
import subprocess
import sys
import tarfile
import types
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'receipts' / '20261127-training-path-scope-audit.json'
NET = ROOT / 'receipts' / '20261127-training-path-network.json'
SRC = ROOT / 'source'

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return {'path': str(p), 'bytes': p.stat().st_size, 'sha256': h.hexdigest()}

class Safe(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError('GLOBAL forbidden')
    def persistent_load(self, pid):
        raise pickle.UnpicklingError('persistent ID forbidden')

def safe_load(f):
    if f.seek(0, 2) > 200_000_000:
        raise ValueError('size cap')
    f.seek(0)
    x = Safe(f).load()
    if type(x) is not tuple or len(x) != 4 or any(type(a) is not list for a in x):
        raise ValueError('schema')
    if len(set(map(len, x))) != 1:
        raise ValueError('lengths')
    for a, t in zip(x, (str, str, str, int)):
        if any(type(v) is not t for v in a):
            raise ValueError('types')
    return x

def get(url):
    r = {'url': url, 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'DMS-readonly-evidence-audit', 'Accept': 'application/vnd.github+json' if 'api.github.com' in url else '*/*'})
        with urllib.request.urlopen(req, timeout=45) as f:
            b = f.read(5_000_001)
            if len(b) > 5_000_000:
                raise ValueError('response cap')
            r.update(status=f.status, headers=dict(f.headers), sha256=hashlib.sha256(b).hexdigest())
            s = b.decode('utf-8')
            r['body'] = json.loads(s) if 'api.github.com' in url else s
    except Exception as e:
        r.update(error=repr(e), status=getattr(e, 'code', None))
    return r

def funcs(text, names, namespace):
    tree = ast.parse(text)
    selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    exec(compile(ast.Module(body=selected, type_ignores=[]), '<author-AST-extract>', 'exec'), namespace)
    return namespace

def git(*args):
    p = subprocess.run(['git', *args], cwd=SRC, capture_output=True, text=True)
    return {'command': ['git', *args], 'exit_code': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}

def main():
    report = {'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'command': [sys.executable, str(Path(__file__).resolve())], 'scope': 'Read-only evidence; only audit scripts and JSON written. No author imports, model construction, training, source or plan edits.', 'commands': [git('status', '--short'), git('rev-parse', 'HEAD'), git('rev-parse', '--is-shallow-repository')]}
    paths = ['data/process.py', 'src/directmultistep/utils/io.py', 'src/directmultistep/helpers.py', 'src/directmultistep/utils/dataset.py', 'src/directmultistep/training/trainer.py', 'use-examples/train-model.py', 'docs/DirectMultiStep/training.md', 'download_files.sh', 'README.md', 'pyproject.toml']
    report['inputs'] = {p: sha(SRC / p) for p in paths}
    history_receipt = ROOT / 'receipts/20261126-architecture-github-history.json'
    history = json.loads(history_receipt.read_text(encoding='utf-8'))
    commits = next(q['body'] for q in history['requests'] if q['url'].endswith('commits?per_page=99'))
    report['existing_history'] = {'receipt': sha(history_receipt), 'commits': [{'sha': c['sha'], 'date': c['commit']['committer']['date'], 'message': c['commit']['message']} for c in commits]}
    latest = commits[0]['sha']
    pub = '27371f237cac00ed545983cf291f6b5189ec0a94'
    before = '3fb441b046861449c9b1460ccc12cc160f9fcbb4'
    base = 'https://api.github.com/repos/batistagroup/DirectMultiStep/'
    urls = [base + 'commits?per_page=100&path=' + p for p in ['data/process.py', 'src/directmultistep/utils/io.py', 'src/directmultistep/helpers.py', 'use-examples/train-model.py']]
    urls += [base + 'commits?per_page=1', base + 'git/trees/' + latest + '?recursive=1', 'https://files.batistalab.com/DirectMultiStep/datasets/']
    for ref in [latest, pub, before]:
        urls += ['https://raw.githubusercontent.com/batistagroup/DirectMultiStep/' + ref + '/' + p for p in paths[:8]]
    if NET.exists():
        network = json.loads(NET.read_text(encoding='utf-8'))['requests']
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            network = list(pool.map(get, urls))
    for p in ['data/process.py', 'src/directmultistep/utils/io.py']:
        historical_urls = ['https://raw.githubusercontent.com/batistagroup/DirectMultiStep/' + c['sha'] + '/' + p for c in commits]
        known = {q['url'] for q in network}
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            network.extend(pool.map(get, [u for u in historical_urls if u not in known]))
    historical = []
    for q in network:
        if 'commits?per_page=100&path=' in q['url'] and isinstance(q.get('body'), list):
            p = q['url'].split('&path=')[1]
            report.setdefault('path_history', {})[p] = [{'sha': c['sha'], 'date': c['commit']['committer']['date'], 'message': c['commit']['message']} for c in q['body']]
            if p in ['data/process.py', 'src/directmultistep/utils/io.py']:
                historical += ['https://raw.githubusercontent.com/batistagroup/DirectMultiStep/' + c['sha'] + '/' + p for c in q['body'] if c['sha'] not in [latest, pub, before]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        network.extend(pool.map(get, list(dict.fromkeys(historical))))
    NET.write_text(json.dumps({'requests': network}, ensure_ascii=False, indent=2), encoding='utf-8')
    report['network_receipt'] = sha(NET)
    report['network_summary'] = [{'url': q['url'], 'status': q.get('status'), 'error': q.get('error'), 'sha256': q.get('sha256')} for q in network]
    report['version_checks'] = []
    for q in network:
        if 'raw.githubusercontent' not in q['url'] or not isinstance(q.get('body'), str):
            continue
        text = q['body']
        p = q['url'].split('/DirectMultiStep/', 1)[1].split('/', 1)[1]
        item = {'url': q['url'], 'sha256': q['sha256'], 'equals_local': text == (SRC / p).read_text(encoding='utf-8') if (SRC / p).exists() else None}
        if p.endswith('io.py'):
            tree = ast.parse(text)
            item['relevant_definitions'] = {n.name: ast.get_source_segment(text, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ['load_dataset_sm', 'load_dataset_nosm', 'convert_dict_of_lists_to_list_of_dicts']}
        if p == 'data/process.py':
            lines = text.splitlines()
            item['split_tail'] = '\n'.join(lines[next((i for i, line in enumerate(lines) if 'Create train/val' in line), len(lines)):])
        report['version_checks'].append(item)
    archive = ROOT / 'downloads/dms-audit-ac42769d-70db-4b48-9435-5b11c2ff0dbe.tar.gz'
    with tarfile.open(archive, 'r:gz') as tf:
        report['official_archive'] = {'input': sha(archive), 'members': [{'name': m.name, 'bytes': m.size} for m in tf.getmembers()]}
    data = ROOT / 'preflight/official-data/unique_dataset_nperms=3_nsms=all_noboth.pkl'
    report['real_input'] = sha(data)
    io_text = (SRC / 'src/directmultistep/utils/io.py').read_text()
    ns = {'Path': Path, 'DatasetDict': dict, 'Any': object, 'pickle': types.SimpleNamespace(load=safe_load, dump=pickle.dump)}
    funcs(io_text, ['load_dataset_sm', 'load_dataset_nosm', 'convert_dict_of_lists_to_list_of_dicts', 'convert_list_of_dicts_to_dict_of_lists'], ns)
    d = ns['load_dataset_sm'](data)
    rows = ns['convert_dict_of_lists_to_list_of_dicts'](d)
    order = list(range(len(rows)))
    random.Random(42).shuffle(order)
    shuffled = [rows[i] for i in order]
    cut = int(len(shuffled) * .95)
    report['real_replay'] = {'method': 'AST-extracted unmodified author loader/converter, primitive-only pickle replacement; real archive input, no author module imported. Only split tail replayed, not whole process.py.', 'input_rows': len(d['products']), 'ds_name': d['ds_name'], 'converted_rows': len(rows), 'seed': 42, 'shuffle_indices': order, 'train_rows': cut, 'val_rows': len(rows) - cut, 'ds_name_characters': [r['ds_name'] for r in rows]}
    original_lists = tuple(d[k] for k in ['products', 'starting_materials', 'path_strings', 'n_steps_list'])
    calls = []
    def spy(**kw):
        calls.append({'rows': len(kw['products']), 'sm_enabled': kw['starting_materials'] is not None, 'mode': kw['mode']})
        return kw
    def replay_load(f):
        return original_lists
    hns = {'Path': Path, 'RoutesDataset': spy, 'pickle': types.SimpleNamespace(load=replay_load), 'open': lambda *a, **k: io.BytesIO(b'')}
    funcs((SRC / 'src/directmultistep/helpers.py').read_text(), ['prepare_datasets'], hns)
    for sm in [True, False]:
        hns['prepare_datasets'](Path('train-same-real-input'), Path('val-same-real-input'), Path('metadata-not-tokenized'), load_sm=sm)
    report['helper_probe'] = {'method': 'AST-extracted prepare_datasets; open/pickle return already schema-validated real four-list payload; RoutesDataset constructor is a spy. Both train/val intentionally same in-memory input ONLY to count forwarding; NOT a candidate split, tokenizer/integration/model test.', 'constructor_calls': calls}
    report['version_real_replays'] = []
    for ref in [before, pub, '238057bd6f2cc98050c6cdf504a5e89cbe208694', latest]:
        q = next(q for q in network if q['url'].endswith(ref + '/src/directmultistep/utils/io.py') and q.get('status') == 200)
        vns = {'DatasetDict': dict}
        funcs(q['body'], ['convert_dict_of_lists_to_list_of_dicts'], vns)
        try:
            value = vns['convert_dict_of_lists_to_list_of_dicts'](d)
            result = {'rows': len(value)}
        except ValueError as e:
            result = {'exception': type(e).__name__, 'message': str(e), 'result_returned': False, 'partition_files_written': False}
        report['version_real_replays'].append({'ref': ref, 'result': result})
    report['history_conclusions'] = {'publication_online_date': '2025-04-08', 'publication_date_evidence': sha(ROOT / 'receipts/20261125-formal-evidence-matrix.json'), 'refactoring_boundary': '3fb441b046861449c9b1460ccc12cc160f9fcbb4, 2025-01-21; commit message explicitly says bringing revised/refactored code from private repo.', 'at_publication': '27371f237cac00ed545983cf291f6b5189ec0a94 (2025-04-08 18:51:04Z) retains ds_name + non-strict zip and split tail: explicit converter path returns six rows. A date-near public commit is NOT proof of actual publication training implementation.', 'later_behavior_change': '238057bd6f2cc98050c6cdf504a5e89cbe208694, 2025-07-28: outer zip becomes strict=True; preceding mainline bb445196ce743317c179ccf8a7f5ee3966051cda, 2025-05-04 is non-strict. Change stops silent truncation but does NOT repair mixed scalar metadata conversion: actual data raises ValueError.', 'latest_known_head': latest, 'latest_scope': 'Latest mainline head from yesterday cached full commits response, fetched immutable file snapshots today. Live HEAD refresh and path-specific history API are rate-limited, so cannot guarantee no commits since cached response.', 'pre2025_scope': 'These two modern paths are 404 on the 2024 mainline snapshots; cannot back-project this implementation to 2024 original code without renamed-path history.', 'history_method': 'Downloaded both paths at all mainline commits in existing 99-per-page response; all success/error responses retained. No git fetch or source changes. This is snapshot bracketing, not blame or complete private/branch history.'}
    report['official_data_availability'] = {'archive': 'All eight members independently enumerated: one unsplit unique SM-expanded training file and N1/N5 test/subsets. No train/val or separately named nosm dataset in this official archive.', 'download_script': 'Publication-date and latest immutable download_files.sh snapshots both advertise proc_ds.tar.gz, not separate train/val or nosm training files. Full script bodies retained in network receipt.', 'documentation': 'Local/publication/latest training docs only describe ModelFactory, TrainingConfig, ModelTrainer and reference train_model.py (underscore), while actual example is train-model.py. Example and prepare_datasets unchanged at three key snapshots, no automatic split.', 'directory_listing': 'Official datasets directory returns HTTP 403; absence in advertised archive is proven, absence across server is NOT established. No guessed download URLs treated as absence proof.', 'author_comment_receipt': sha(ROOT / 'receipts/20261126-architecture-github-raw.json'), 'author_comment_url': 'https://github.com/batistagroup/DirectMultiStep/issues/22#issuecomment-4688706641', 'author_comment': '2026-06-12 author explicitly cannot tell whether process recreates exactly training file; directs to unique_* in proc_ds archive. Confirms material source, not partition provenance.'}
    report['execution_attempts'] = [{'command': report['command'], 'exit_code': 1, 'phase': 'First run saved network responses, then failed parsing URL containing repeated DirectMultiStep segment (docs directory read attempted). No replay/models executed. Fixed audit parser only; retry reused saved network responses.'}, {'command': report['command'], 'exit_code': 0, 'phase': 'Completed restricted real-data replay and evidence receipt.'}]
    report['call_chain'] = {'example': 'use-examples/train-model.py:29-65 names two external processed PKLs and calls helpers.prepare_datasets(load_sm=True); :67-72 creates model and trains (NOT executed).', 'helper': 'helpers.py:15-39 unpacks exactly four lists from each external PKL, optionally sets SM=None; no loader utility/converter/split invocation.', 'dataset': 'utils/dataset.py:101-142 stores provided lists; len=products length; :127-172 toggles training with/without SM, no internal split.', 'trainer': 'training/trainer.py:90-122 wraps both datasets in DataLoader; :124-147 forwards both to fit, no internal partition.', 'process': 'data/process.py:190-208 is separate preprocessing script, not imported by training. If reached on unique input, emits 5/1 files. Earlier top-level raw PaRoutes generation and filename inconsistencies can stop execution before split.', 'search': 'All local source text searched for random_split, train_test_split, prepare_datasets, ModelTrainer, .fit and converter; only example training call and process converter call found. No notebook found; not proof no private/deleted/external entry exists.'}
    report['guardrails'] = ['Six-row conversion is conditional on explicit loader->converter path with ds_name string; training does not necessarily traverse it.', 'No evidence that published training used six rows, or that published train/validation leaked. Corrected full-row 95/5 overlap in previous receipt is hypothetical.', 'Nosm loader still expects four-list tuple then ignores SM; process.py remove_sm_from_ds writes three-list tuple, incompatible with prepare_datasets and load_dataset_nosm. load_sm=False with original four-list PKLs is supported; dropping SM is not a deduplication of SM-expanded rows.']
    report['remaining_minimum_boundary'] = {'allowed_now': ['Static provenance/history audit and restricted primitive-only data loading; no training or model execution.', 'Real four-list archived data may be forwarded in data-only audit without six-row conversion, including load_sm=False, explicitly not publication-equivalent training admission.'], 'publication_training_blocked_until': ['Obtain author-used train and val PKL bytes or authoritative partition manifest with hashes and route IDs; verify size/schema and actual disjointness/overlap.', 'For no-SM published reproduction obtain exact no-SM train/val construction and dedup/augmentation protocol; disabling SM on SM-expanded rows alone is not equivalence.', 'If selecting a new split, declare independent experiment, define route-group split before augmentation and record manifest; do not call it author split or silently patch source.'], 'existing_public_test_boundary': 'Archived N1/N5 route membership and previous data-only overlap evidence remain usable; no promotion to published metric/training equivalence.'}
    report['commands'].append(git('status', '--short'))
    report['unchanged_source_inputs'] = all(sha(SRC / p) == v for p, v in report['inputs'].items())
    report['script'] = sha(Path(__file__))
    report['exit_code'] = 0
    report['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'receipt': str(OUT), 'network': str(NET), 'network_failures': [q['url'] for q in network if q.get('status') != 200], 'replay': report['real_replay'], 'history': report.get('path_history'), 'source_unchanged': report['unchanged_source_inputs']}, ensure_ascii=False))

if __name__ == '__main__':
    main()
