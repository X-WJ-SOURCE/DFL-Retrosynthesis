import datetime, hashlib, json, pathlib, shutil, urllib.request
R = pathlib.Path(r'D:\LatentState-assets\directmultistep-reproduction')
O = R / 'preflight' / 'stock-audit'
O.mkdir(exist_ok=True)
receipt = {'scope': 'official stock acquisition only', 'attempts': []}
def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def hashes(p):
    b = p.read_bytes()
    return {'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest(), 'md5': hashlib.md5(b).hexdigest()}
def fetch(url, dest):
    a = {'url': url, 'started_utc': now(), 'destination': str(dest)}
    receipt['attempts'].append(a)
    try:
        with urllib.request.urlopen(url, timeout=45) as response:
            a.update(final_url=response.url, http_status=response.status, headers={k: v for k, v in response.headers.items() if k.lower() not in ('set-cookie', 'authorization')})
            with dest.open('xb') as f:
                shutil.copyfileobj(response, f)
        a.update(hashes(dest))
        a['success'] = True
        return True
    except Exception as e:
        a.update(success=False, error=repr(e))
        return False
    finally:
        a['finished_utc'] = now()
        (O / 'acquisition.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
meta = O / 'zenodo-7341155.json'
if not meta.exists():
    if not fetch('https://zenodo.org/api/records/7341155', meta):
        raise SystemExit('Official metadata failed; first error recorded, no blind retry')
m = json.loads(meta.read_text(encoding='utf-8'))
receipt['metadata'] = {'path': str(meta), **hashes(meta)}
receipt['stocks'] = []
for n in ('n1', 'n5'):
    spec = next(x for x in m['files'] if x['key'] == f'stock_{n}.txt')
    target = R / 'source' / 'data' / 'paroutes' / f'{n}-stock.txt'
    target.parent.mkdir(exist_ok=True)
    row = {'dataset': n, 'official_metadata': spec, 'destination': str(target)}
    receipt['stocks'].append(row)
    candidates = [target, pathlib.Path(fr'D:\LatentState-assets\paroutes-v2\stock_{n}.txt'), pathlib.Path(fr'D:\LatentState-assets\paroutes-v1\data\{n}-stock.txt')]
    row['existing_candidates'] = []
    reused = None
    for p in candidates:
        if p.is_file():
            h = hashes(p)
            matched = spec['checksum'] == 'md5:' + h['md5'] and spec['size'] == h['bytes']
            row['existing_candidates'].append({'path': str(p), **h, 'official_match': matched})
            if matched and reused is None:
                reused = p
    if reused:
        if reused != target:
            shutil.copyfile(reused, target)
        row.update(action='reused_verified_local_file', copied_from=str(reused), copied_utc=now())
    else:
        url = f'https://zenodo.org/record/7341155/files/stock_{n}.txt?download=1'
        part = O / f'{n}-stock.download'
        if not fetch(url, part):
            alternate = spec['links']['self']
            if alternate == url or not fetch(alternate, O / f'{n}-stock.alternate.download'):
                row['status'] = 'BLOCKED'
                continue
            part = O / f'{n}-stock.alternate.download'
        h = hashes(part)
        if spec['checksum'] != 'md5:' + h['md5'] or spec['size'] != h['bytes']:
            row.update(status='BLOCKED', reason='official size or MD5 mismatch', **h)
            continue
        if target.exists():
            raise RuntimeError(f'Refusing overwrite {target}')
        shutil.copyfile(part, target)
        row['action'] = 'downloaded_official'
    h = hashes(target)
    row.update(**h, official_md5_match=spec['checksum'] == 'md5:' + h['md5'], official_size_match=spec['size'] == h['bytes'], status='PASS')
receipt['finished_utc'] = now()
(O / 'acquisition.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
print(json.dumps(receipt, indent=2))
