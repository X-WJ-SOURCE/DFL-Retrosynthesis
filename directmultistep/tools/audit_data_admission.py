import ast
import collections
import datetime
import hashlib
import json
import pickle
import random
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'preflight' / 'official-data'
OUTPUT = ROOT / 'receipts' / '20261127-data-admission-audit.json'
NAMES = ['unique_dataset_nperms=3_nsms=all_noboth.pkl', 'n1_dataset_nperms=1_nsms=1.pkl', 'n5_dataset_nperms=1_nsms=1.pkl', 'n1+n5_dataset_nperms=1_nsms=1.pkl', 'n1_shuffled_seed42_n500.pkl', 'n5_shuffled_seed42_n500.pkl', 'n1_shuffled_seed42_n500_subset50_seed1337.pkl', 'n5_shuffled_seed42_n500_subset50_seed42.pkl']


class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError('GLOBAL forbidden: %s.%s' % (module, name))

    def persistent_load(self, pid):
        raise pickle.UnpicklingError('persistent ID forbidden')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return {'bytes': path.stat().st_size, 'sha256': h.hexdigest()}


def load(name):
    p = DATA / name
    if p.stat().st_size > 200_000_000:
        raise ValueError('pickle size cap exceeded: ' + name)
    with p.open('rb') as f:
        d = DataOnlyUnpickler(f).load()
        if f.read(1):
            raise ValueError('trailing data: ' + name)
    if type(d) is not tuple or len(d) != 4 or any(type(x) is not list for x in d):
        raise ValueError('non-primitive tuple/list schema: ' + name)
    if len({len(x) for x in d}) != 1:
        raise ValueError('unequal field lengths: ' + name)
    for field, expected in zip(d, (str, str, str, int)):
        if any(type(x) is not expected for x in field):
            raise ValueError('unexpected field element type: ' + name)
    return d


def tree_key(path):
    tree = ast.literal_eval(path)
    def visit(node):
        if type(node) is not dict or type(node.get('smiles')) is not str or not node['smiles'] or set(node) - {'smiles', 'children'}:
            raise ValueError('invalid route node')
        if 'children' not in node:
            return (node['smiles'],), 0, (node['smiles'],)
        children = node['children']
        if type(children) is not list or not children:
            raise ValueError('invalid children')
        parsed = [visit(c) for c in children]
        return (node['smiles'], tuple(sorted((x[0] for x in parsed)))), 1 + max(x[1] for x in parsed), tuple(v for x in parsed for v in x[2])
    return visit(tree)


def overlap(rows, test):
    inds, path_set, norm_set, product_set = rows
    exact = sum(test[2][i] in path_set for i in range(len(test[0])))
    normalized = sum(test[3][i] in norm_set for i in range(len(test[0])))
    product = sum(p in product_set for p in test[0])
    return {'test_rows': len(test[0]), 'exact_path_rows': exact, 'normalized_route_rows': normalized,
            'normalized_route_unique': len(norm_set & set(test[3])), 'product_rows': product,
            'product_unique': len(product_set & set(test[0]))}


def main():
    r = {'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'scope': 'data admission only; no inference/training/paper equivalence', 'method': {'pickle': 'size <=200MB; subclass Unpickler forbids GLOBAL/find_class and persistent IDs; exact tuple of four primitive lists and all item types validated; no raw pickle.load or eval', 'route': 'ast.literal_eval, strict smiles/children tree; normalize by recursively sorting child subtree tuples (SMILES literal, no chemical canonicalization)', 'split': 'literal process.py first zips values including ds_name string (six characters), then seed42 shuffle and 95/5 cut; full-row seed42 split is separately reported as hypothetical corrected-intent scenario, not a source-produced split', 'duplicate': 'full (product, SM, path, steps) rows, exact path strings, and sibling-order normalized unique route keys counted separately'}, 'inputs': {}, 'datasets': {}, 'comparisons': {}, 'split': {}, 'limitations': [], 'command': [sys.executable, str(Path(__file__).resolve())]}
    try:
        for rel in ['source/data/process.py', 'source/src/directmultistep/utils/pre_process.py', 'source/src/directmultistep/utils/io.py', 'source/src/directmultistep/helpers.py', 'source/src/directmultistep/utils/dataset.py', 'source/src/directmultistep/training/config.py', 'source/src/directmultistep/training/trainer.py', 'source/use-examples/train-model.py', 'source/data/configs/logbook/van_sm_6x3_6x3_256_noboth_seed=42/training_config.yaml']:
            p = ROOT / rel
            r['inputs'][rel] = sha(p)
        cache = {}
        datasets = {}
        for name in NAMES:
            print('Inspecting', name, flush=True)
            r['inputs']['preflight/official-data/' + name] = sha(DATA / name)
            products, sms, paths, steps = load(name)
            normalized = []
            mismatch = collections.Counter()
            for p, sm, path, step in zip(products, sms, paths, steps):
                if path not in cache:
                    if len(path) > 100000:
                        raise ValueError('route length cap exceeded')
                    cache[path] = tree_key(path)
                key, depth, leaves = cache[path]
                normalized.append(key)
                mismatch['product'] += p != key[0]
                mismatch['steps'] += step != depth
                mismatch['SM_not_leaf'] += sm not in leaves
            full = list(zip(products, sms, paths, steps))
            unique_paths = set(paths)
            unique_routes = set(normalized)
            datasets[name] = (products, sms, paths, normalized, full)
            r['datasets'][name] = {'schema': 'tuple[list[str] products, list[str] starting_materials, list[str] path_strings, list[int] n_steps_list]', 'rows': len(full), 'unique_full_rows': len(set(full)), 'duplicate_full_rows': len(full)-len(set(full)), 'unique_exact_paths': len(unique_paths), 'duplicate_exact_path_rows': len(full)-len(unique_paths), 'unique_normalized_routes': len(unique_routes), 'duplicate_normalized_route_rows': len(full)-len(unique_routes), 'unique_products': len(set(products)), 'unique_product_SM_pairs': len(set(zip(products,sms))), 'schema_mismatches': dict(mismatch), 'steps_min_max': [min(steps),max(steps)]}
            del full
        base_name = NAMES[0]
        base = datasets[base_name]
        n = len(base[0])
        # load_dataset_sm includes ds_name; convert_dict_of_lists_to_list_of_dicts
        # zips ALL values, so the short ds_name string truncates the split input.
        ds_name = base_name.split('_')[0]
        literal_indices = list(range(min(n, len(ds_name))))
        random.seed(42)
        random.shuffle(literal_indices)
        literal_cut = int(len(literal_indices) * .95)
        literal_split = {'train': literal_indices[:literal_cut], 'validation': literal_indices[literal_cut:]}
        r['literal_source_split'] = {'ds_name': ds_name, 'source_io_behavior': 'load_dataset_sm adds ds_name string; convert_dict_of_lists_to_list_of_dicts uses zip(*dict_of_lists.values()), truncated to len(ds_name)', 'source_seed': 42, 'indices_zero_based': literal_split, 'train_rows': len(literal_split['train']), 'validation_rows': len(literal_split['validation']), 'train_validation_normalized_route_overlap': len({base[3][i] for i in literal_split['train']} & {base[3][i] for i in literal_split['validation']}), 'test_overlap': {name: {group: {'exact_path_rows': sum(p in {base[2][i] for i in ids} for p in datasets[name][2]), 'normalized_route_rows': sum(p in {base[3][i] for i in ids} for p in datasets[name][3])} for group, ids in literal_split.items()} for name in NAMES[1:3]}}
        indices = list(range(n))
        random.seed(42)
        random.shuffle(indices)
        cut = int(n * .95)
        split = {'train': indices[:cut], 'validation': indices[cut:]}
        r['split'] = {'source_seed': 42, 'validation_fraction': .05, 'boundary': cut, 'train_rows': cut, 'validation_rows': n-cut, 'indices_zero_based': {'train': {'first_20': split['train'][:20], 'last_20': split['train'][-20:]}, 'validation': {'first_20': split['validation'][:20], 'last_20': split['validation'][-20:]}}, 'index_order_sha256': {k: hashlib.sha256(','.join(map(str,v)).encode('ascii')).hexdigest() for k,v in split.items()}, 'archived_split_files_present': {k: (DATA / ('unique_dataset_nperms=3_nsms=all_noboth_' + ('train=0.95' if k == 'train' else 'val=0.05') + '.pkl')).exists() for k in split}, 'note': 'HYPOTHETICAL corrected full-row split only. Literal process.py zip over ds_name yields six rows instead; no archived split bytes to verify execution'}
        test_names = NAMES[1:3]
        for group, ids in [('full', range(n)), *split.items()]:
            ids = list(ids) if group == 'full' else ids
            paths = {base[2][i] for i in ids}
            norms = {base[3][i] for i in ids}
            products = {base[0][i] for i in ids}
            full = {(base[0][i], base[1][i], base[2][i], base[4][i][3]) for i in ids}
            r['split'][group + '_distinct'] = {'exact_paths': len(paths), 'normalized_routes': len(norms), 'products': len(products), 'full_rows': len(full)}
            r['comparisons'][group] = {}
            for name in test_names:
                test = datasets[name]
                item = overlap((ids,paths,norms,products),test)
                item['exact_full_rows'] = sum(row in full for row in test[4])
                r['comparisons'][group][name] = item
            del full,paths,norms,products
        train_n = {base[3][i] for i in split['train']}
        val_n = {base[3][i] for i in split['validation']}
        train_p = {base[2][i] for i in split['train']}
        val_p = {base[2][i] for i in split['validation']}
        r['split']['train_validation_overlap'] = {'normalized_unique_routes': len(train_n & val_n), 'exact_unique_paths': len(train_p & val_p), 'validation_rows_with_normalized_route_in_train': sum(base[3][i] in train_n for i in split['validation']), 'validation_rows_with_exact_path_in_train': sum(base[2][i] in train_p for i in split['validation'])}
        for name in NAMES[1:]:
            d = datasets[name]
            r['comparisons']['test_membership_' + name] = {'n1_full_rows': sum(row in set(datasets[NAMES[1]][4]) for row in d[4]), 'n5_full_rows': sum(row in set(datasets[NAMES[2]][4]) for row in d[4])}
        r['limitations'] = ['The archived training file is augmented (route permutations and starting-material choices), not independent routes.', 'No archived train/validation partition PKLs or underlying all_routes/n1-routes/n5-routes JSON present; cannot verify actual published partition, original route provenance, or preprocessing noboth generation.', 'Critical literal split bug: io.py load_dataset_sm adds ds_name="unique" and convert_dict_of_lists_to_list_of_dicts zips across this six-character string, truncating to six records; literal process.py yields five train and one validation row, not 95/5 of 1,340,243. Additionally process.py contains inconsistent filenames and nperms=3 naming despite n_perms=1; it is not executable provenance proof for archived training data.', 'Sibling-order normalization preserves exact SMILES and tree topology; does not equate chemically equivalent SMILES or alternative syntheses.', 'Source seed and reconstructed indices establish a conditional split only, not paper equivalence; publication 8/24 and public 6/24 remain BLOCKED.']
        r['status'] = 'BLOCKED_PUBLICATION_EQUIVALENCE'
        r['exit_code'] = 0
    except Exception as e:
        r['status'] = 'AUDIT_ERROR'
        r['error'] = str(e)
        r['traceback'] = traceback.format_exc()
        r['exit_code'] = 2
    finally:
        r['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        r['script'] = sha(Path(__file__).resolve())
        OUTPUT.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding='utf-8')
        print('Receipt:', OUTPUT, 'status:', r['status'], flush=True)
    return r['exit_code']


if __name__ == '__main__':
    sys.exit(main())
