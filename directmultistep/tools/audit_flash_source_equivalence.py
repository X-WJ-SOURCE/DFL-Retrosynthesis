import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

R = Path('/mnt/d/LatentState-assets/directmultistep-reproduction')
S = R / 'source'
COMMIT = '95608cd266ebe85303a44e44808644a0f9e3380e'

def digest(b):
    return hashlib.sha256(b).hexdigest()

def run(prefix, args):
    p = subprocess.run(prefix + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={**os.environ, 'GIT_OPTIONAL_LOCKS': '0'})
    return {'argv': prefix + args, 'exit_code': p.returncode, 'stdout': p.stdout.decode('utf-8', 'replace'), 'stderr': p.stderr.decode('utf-8', 'replace')}

def verify_tracked():
    prefix = ['git', '-C', str(S)]
    head = run(prefix, ['rev-parse', 'HEAD'])['stdout'].strip()
    listing = subprocess.check_output(prefix + ['ls-tree', '-rz', '--full-tree', COMMIT])
    rows = []
    for entry in listing.split(b'\0'):
        if not entry:
            continue
        meta, name = entry.split(b'\t', 1)
        mode, kind, oid = meta.decode().split()
        path = name.decode()
        assert kind == 'blob' and mode in ['100644', '100755'], (path, mode, kind)
        blob = subprocess.check_output(prefix + ['cat-file', 'blob', oid])
        actual = (S / path).read_bytes()
        exact = actual == blob
        text = b'\0' not in blob and b'\0' not in actual
        eol_equal = text and actual.replace(b'\r\n', b'\n') == blob.replace(b'\r\n', b'\n')
        rows.append({'path': path, 'commit_mode': mode, 'stat_mode': oct((S / path).stat().st_mode),
            'blob_oid': oid, 'commit_sha256': digest(blob), 'worktree_sha256': digest(actual),
            'commit_bytes': len(blob), 'worktree_bytes': len(actual), 'exact_bytes': exact,
            'eol_only': not exact and eol_equal, 'content_equivalent': exact or eol_equal,
            'commit_crlf': blob.count(b'\r\n'), 'worktree_crlf': actual.count(b'\r\n')})
    index = subprocess.check_output(prefix + ['ls-files', '-s', '-z'])
    tree_expected = {row['path']: (row['commit_mode'], row['blob_oid']) for row in rows}
    index_actual = {}
    for entry in index.split(b'\0'):
        if entry:
            meta, name = entry.split(b'\t', 1)
            mode, oid, stage = meta.decode().split()
            assert stage == '0'
            index_actual[name.decode()] = (mode, oid)
    return {'commit': head, 'required_commit': COMMIT, 'tracked_count': len(rows),
        'index_matches_fixed_commit': index_actual == tree_expected,
        'all_tracked_content_equivalent': all(r['content_equivalent'] for r in rows),
        'exact_bytes_count': sum(r['exact_bytes'] for r in rows), 'eol_only_count': sum(r['eol_only'] for r in rows),
        'substantive_differences': [r['path'] for r in rows if not r['content_equivalent']], 'files': rows,
        'pass': head == COMMIT and index_actual == tree_expected and all(r['content_equivalent'] for r in rows)}

if __name__ == '__main__':
    report = {'utc': datetime.now(timezone.utc).isoformat(), 'read_only': True,
        'normalization': 'Only CRLF to LF for NUL-free files; no whitespace or text edits ignored.', 'git': {}}
    prefixes = {'wsl': ['git', '-C', str(S)], 'windows': ['/mnt/d/Git/cmd/git.exe', '-C', 'D:/LatentState-assets/directmultistep-reproduction/source']}
    for label, prefix in prefixes.items():
        commands = [['--version'], ['status', '--porcelain'], ['diff', '--raw', '--no-abbrev'], ['diff', '--numstat'],
            ['diff', '--summary'], ['diff', '--cached', '--raw', COMMIT], ['ls-files', '--eol'],
            ['config', '--show-origin', '--get-regexp', 'core\.(filemode|autocrlf|eol|safecrlf)'],
            ['check-attr', '-a', '--', '.gitignore', 'download_files.sh', 'src/directmultistep/generate.py'],
            ['diff', '--ignore-space-at-eol', '--numstat']]
        report['git'][label] = [run(prefix, a) for a in commands]
    report['verification'] = verify_tracked()
    report['interpretation'] = 'Use per-file raw/normalized hashes to distinguish any EOL-only files; raw modes expose execute-bit differences. No substantive differences may be waived.'
    out = R / 'receipts/20261127-flash-source-equivalence.json'
    assert not out.exists()
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report['verification'].items() if k != 'files'}, indent=2))
    print(out)
    raise SystemExit(0 if report['verification']['pass'] else 1)
