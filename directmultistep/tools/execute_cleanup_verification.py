import datetime
import hashlib
import json
from pathlib import Path
import stat
import sys
import zlib

ROOT = Path(r'D:\LatentState-assets\directmultistep-reproduction')
OLD = Path(r'D:\LatentState-assets\retrostar-reproduction')
PREFIX = ROOT / 'receipts' / '20261125T073651Z'
STATE = ROOT / 'receipts' / '20261125-approved-cleanup-preverification.json'

def load(suffix):
    return json.loads(Path(str(PREFIX) + suffix + '.json').read_text(encoding='utf-8'))

def verify(record):
    p = Path(record['path'])
    result = {'path': str(p), 'expected_bytes': record['bytes'], 'expected_sha256': record['sha256']}
    try:
        before = p.stat()
        assert p.is_file() and not p.is_symlink()
        assert all(not (parent.stat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT) for parent in [p, *p.parents])
        sha = hashlib.sha256()
        md5 = hashlib.md5()
        crc = 0
        n = 0
        with p.open('rb') as f:
            while True:
                b = f.read(4 * 1024 * 1024)
                if not b:
                    break
                sha.update(b)
                md5.update(b)
                crc = zlib.crc32(b, crc)
                n += len(b)
        after = p.stat()
        actual = {'bytes': n, 'sha256': sha.hexdigest(), 'md5': md5.hexdigest(), 'crc32': f'{crc & 0xffffffff:08x}'}
        result.update(actual)
        result['unchanged_during_read'] = (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
        result['matches'] = result['unchanged_during_read'] and all(actual[k] == record[k] for k in actual)
    except Exception as exc:
        result.update({'matches': False, 'error': str(exc)})
    return result

def save(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write('\n')

manifest = load('-precleanup-manifest')
paths = load('-deletable-absolute-paths')
frozen = load('-frozen-evidence')
assert len(paths) == len(set(paths)) == 445
assert frozen['count'] == len(frozen['files']) == 196
records = {r['path']: r for r in manifest['candidates']}
assert set(paths) == {r['path'] for r in manifest['candidates'] if r['deletable']}
for text in paths:
    p = Path(text)
    allowed = p == OLD / 'downloads/ORIGINAL-inventory.csv.gz.part' or p.parent == OLD / 'downloads/inventory-ranges' or p.parent == OLD / 'download-chunks/template_rules_1.dat'
    assert p.is_absolute() and allowed and p.suffix.lower() != '.json' and '__pycache__' not in p.parts, text
assert not set(paths).intersection(r['path'] for r in frozen['files'])
now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
if sys.argv[1] == 'before':
    candidates = [verify(records[p]) for p in paths]
    evidence = [verify(r) for r in frozen['files']]
    retained = [verify(r) for r in manifest['candidates'] if not r['deletable']]
    result = {'created_utc': now, 'candidate_count': len(candidates), 'candidate_bytes': sum(records[p]['bytes'] for p in paths), 'candidate_checks': candidates, 'frozen_checks': evidence, 'retained_checks': retained, 'all_passed': all(r['matches'] for r in candidates + evidence + retained)}
    save(STATE, result)
    print(json.dumps({'receipt': str(STATE), 'candidate_count': len(candidates), 'candidate_bytes': result['candidate_bytes'], 'frozen_count': len(evidence), 'retained_count': len(retained), 'all_passed': result['all_passed'], 'failures': [r for r in candidates + evidence + retained if not r['matches']]}, ensure_ascii=False))
    assert result['all_passed']
elif sys.argv[1] == 'after':
    before = json.loads(STATE.read_text(encoding='utf-8'))
    assert before['all_passed']
    deletion = [{'path': p, 'bytes': records[p]['bytes'], 'sha256_before': records[p]['sha256'], 'verified_before': True, 'absent_after': not Path(p).exists(), 'deletion_method': 'DeleteFile'} for p in paths]
    evidence = [verify(r) for r in frozen['files']]
    retained = [verify(r) for r in manifest['candidates'] if not r['deletable']]
    deleted = [r for r in deletion if r['absent_after']]
    result = {'created_utc': now, 'precleanup_manifest': str(PREFIX) + '-precleanup-manifest.json', 'preverification': str(STATE), 'deletion_method': 'DeleteFile only; explicit absolute paths in batches', 'actual_deleted_count': len(deleted), 'actual_deleted_bytes': sum(r['bytes'] for r in deleted), 'files': deletion, 'frozen_count': len(evidence), 'frozen_all_present_and_hashes_unchanged': all(r['matches'] for r in evidence), 'frozen_checks': evidence, 'retained_count': len(retained), 'retained_all_present_and_hashes_unchanged': all(r['matches'] for r in retained), 'retained_checks': retained, 'all_passed': len(deleted) == 445 and all(r['matches'] for r in evidence + retained), 'shared_assets_and_environments_modified': False}
    target = ROOT / 'receipts' / (now + '-actual-cleanup-receipt.json')
    save(target, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('files', 'frozen_checks', 'retained_checks')}, ensure_ascii=False))
    print('Receipt:', target)
    assert result['all_passed']
else:
    raise ValueError('Expected before or after')
