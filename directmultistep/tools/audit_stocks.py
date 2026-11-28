import ast, collections, datetime, hashlib, io, json, os, pathlib, pickle, sys
R = pathlib.Path('/mnt/d/LatentState-assets/directmultistep-reproduction')
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.path.insert(0, str(R / 'source/src'))
class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f'Global forbidden: {module}.{name}')
    def persistent_load(self, pid):
        raise pickle.UnpicklingError('Persistent ID forbidden')
def digest(p):
    b = p.read_bytes()
    return {'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()}
if '--inspect' in sys.argv:
    for n in ('n1', 'n5'):
        p = R / f'preflight/official-data/{n}_dataset_nperms=1_nsms=1.pkl'
        data = DataOnlyUnpickler(io.BytesIO(p.read_bytes())).load()
        print(n, type(data).__name__, [{'type':type(x).__name__, 'length':len(x), 'first':x[0]} for x in data])
    raise SystemExit(0)
from directmultistep.utils.io import load_commercial_stock
from directmultistep.utils.pre_process import canonicalize_smiles, find_leaves
from directmultistep.utils.post_process import find_paths_with_commercial_sm
from rdkit import Chem, rdBase
rec = {'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'scope':'stocks and existing references only; no model generation', 'rdkit':rdBase.rdkitVersion, 'pickle_safety':'find_class and persistent_load forbidden; path strings parsed with ast.literal_eval, never eval', 'datasets':[], 'source_artifacts':{}}
for rel in ('utils/io.py','utils/pre_process.py','utils/post_process.py'):
    p = R / 'source/src/directmultistep' / rel
    rec['source_artifacts'][str(p)] = digest(p)
for n in ('n1', 'n5'):
    p = R / 'source/data/paroutes' / f'{n}-stock.txt'
    raw = p.read_text().splitlines()
    stripped = [x.strip() for x in raw]
    valid, invalid, empty, canonical = [], [], [], []
    for i, s in enumerate(stripped):
        if not s:
            empty.append(i+1)
        try:
            cs = canonicalize_smiles(s)
            canonical.append(cs)
            if Chem.MolFromSmiles(s).GetNumAtoms() > 0:
                valid.append(i+1)
        except Exception as e:
            invalid.append({'line':i+1, 'error':str(e)})
    stock = load_commercial_stock(p)
    assert stock == set(canonical)
    reference = R / f'preflight/official-data/{n}_dataset_nperms=1_nsms=1.pkl'
    data = DataOnlyUnpickler(io.BytesIO(reference.read_bytes())).load()
    assert isinstance(data, (tuple,list)) and len(data) == 4
    assert all(isinstance(x,list) for x in data)
    products, sms, paths, steps = data
    assert len({len(x) for x in data}) == 1
    occurrence = collections.Counter()
    raw_occurrence = collections.Counter()
    failures = []
    inputs = []
    for i, path in enumerate(paths):
        assert isinstance(path,str)
        tree = ast.literal_eval(path)
        def validate(node):
            assert isinstance(node,dict) and isinstance(node.get('smiles'),str)
            assert set(node) <= {'smiles','children'}
            if 'children' in node:
                assert isinstance(node['children'],list) and node['children']
                for c in node['children']:
                    validate(c)
        validate(tree)
        leaves = find_leaves(tree)
        canon = [canonicalize_smiles(s) for s in leaves]
        raw_occurrence.update(leaves)
        occurrence.update(canon)
        missing = [s for s in canon if s not in stock]
        if missing:
            failures.append({'index_zero_based':i,'missing':missing})
        inputs.append([(path,canon)])
    filtered = find_paths_with_commercial_sm(inputs,stock)
    kept = sum(bool(x) for x in filtered)
    assert kept == len(paths)-len(failures)
    missing_unique = sorted(set(occurrence)-stock)
    row = {'dataset':n,'stock_path':str(p), **digest(p), 'lines':len(raw), 'nonempty_lines':sum(bool(x) for x in stripped), 'valid_nonempty_molecule_lines':len(valid), 'empty_line_numbers':empty, 'invalid':invalid,'raw_unique':len(set(stripped)), 'raw_duplicate_rows':len(stripped)-len(set(stripped)), 'canonical_unique':len(stock), 'canonical_duplicate_rows':len(canonical)-len(stock), 'author_loader_exact_match':True, 'reference_path':str(reference), 'reference_digest':digest(reference),'observed_schema':{'outer':type(data).__name__,'fields':[{'type':type(x).__name__,'length':len(x),'first_item_type':type(x[0]).__name__} for x in data], 'path_first_node_keys':sorted(ast.literal_eval(paths[0]))},'reference_routes':len(paths),'leaf_occurrences':sum(occurrence.values()),'raw_unique_leaves':len(raw_occurrence),'canonical_unique_leaves':len(occurrence),'missing_unique_leaves':missing_unique,'missing_leaf_occurrences':sum(occurrence[s] for s in missing_unique),'routes_with_missing_leaves':failures,'author_stock_filter_retained_references':kept,'stock_extra_canonical_molecules':len(stock-set(occurrence))}
    row['status'] = 'PASS' if not invalid and not empty and not failures and kept == len(paths) else 'BLOCKED'
    rec['datasets'].append(row)
rec['status'] = 'PASS_STOCK_READY' if all(x['status']=='PASS' for x in rec['datasets']) else 'BLOCKED'
rec['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
rec['script'] = digest(pathlib.Path(__file__))
out = R / 'receipts/20261126-official-stock-audit.json'
out.write_text(json.dumps(rec,indent=2),encoding='utf-8')
print(json.dumps(rec,indent=2))
