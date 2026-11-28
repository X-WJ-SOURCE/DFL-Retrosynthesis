import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

COMMIT = '95608cd266ebe85303a44e44808644a0f9e3380e'

def audit_source(root, output):
    repo = root / 'source'
    def git(*args, data=None):
        return subprocess.check_output(['git', '-C', str(repo), *args], input=data)
    def h(data):
        return hashlib.sha256(data).hexdigest()
    result = {'utc': datetime.now(timezone.utc).isoformat(), 'commit': git('rev-parse', 'HEAD').decode().strip(),
              'normalization_policy': 'Git hash-object --path applies effective Git attributes and configured clean EOL rules. Independently allow ONLY exact bytes or CRLF-to-LF substitution, never arbitrary whitespace.', 'files': []}
    assert result['commit'] == COMMIT
    result['diagnostics'] = {}
    for flag in ['--raw', '--summary', '--numstat']:
        result['diagnostics'][flag] = git('diff', flag).decode()
    result['diagnostics']['representative_diff'] = git('diff', '--', 'src/directmultistep/generate.py', 'src/directmultistep/model/default_configs/flash_10M.yaml').decode()
    for key in ['core.autocrlf', 'core.filemode', 'core.eol']:
        p = subprocess.run(['git', '-C', str(repo), 'config', '--show-origin', '--get', key], capture_output=True)
        result['diagnostics'][key] = p.stdout.decode()
    result['attributes_files'] = {}
    for p in repo.rglob('.gitattributes'):
        if '.git' not in p.relative_to(repo).parts:
            result['attributes_files'][str(p.relative_to(repo))] = {'sha256': h(p.read_bytes()), 'content': p.read_text()}
    bad = []
    for entry in git('ls-tree', '-r', '-z', 'HEAD').split(b'\0'):
        if not entry:
            continue
        meta, name = entry.split(b'\t', 1)
        mode, kind, oid = meta.decode().split()
        name = name.decode()
        assert kind == 'blob', 'Unsupported tracked object'
        expected = git('cat-file', 'blob', 'HEAD:' + name)
        path = repo / name
        actual = path.read_bytes()
        attrs = git('check-attr', '-a', '--', name).decode()
        normalized = actual.replace(b'\r\n', b'\n')
        expected_lf = expected.replace(b'\r\n', b'\n')
        # Git's effective clean conversion, not a hand-written whitespace normalizer.
        clean_oid = git('hash-object', '--path=' + name, '--stdin', data=actual).decode().strip()
        clean = git('cat-file', 'blob', clean_oid) if clean_oid == oid else None
        category = 'exact' if actual == expected else ('CRLF_LF_only' if normalized == expected_lf and clean_oid == oid else 'SUBSTANTIVE_OR_UNSUPPORTED')
        row = {'path': name, 'git_mode': mode, 'filesystem_mode': oct(path.stat().st_mode & 0o777),
               'head_blob': oid, 'git_clean_blob': clean_oid, 'effective_attributes': attrs,
               'head_bytes': len(expected), 'actual_bytes': len(actual), 'head_sha256': h(expected), 'raw_sha256': h(actual),
               'git_normalized_sha256': h(clean) if clean is not None else None,
               'crlf_to_lf_sha256': h(normalized), 'head_crlf': expected.count(b'\r\n'), 'actual_crlf': actual.count(b'\r\n'),
               'actual_lone_cr': actual.count(b'\r') - actual.count(b'\r\n'), 'classification': category}
        if actual != expected and category == 'CRLF_LF_only':
            row['difference_scope'] = {'only_CR_before_LF': True, 'affected_lines': [i for i, line in enumerate(actual.splitlines(keepends=True), 1) if line.endswith(b'\r\n')]}
        if category == 'SUBSTANTIVE_OR_UNSUPPORTED':
            bad.append(name)
        result['files'].append(row)
    result['counts'] = {k: sum(x['classification'] == k for x in result['files']) for k in ['exact', 'CRLF_LF_only', 'SUBSTANTIVE_OR_UNSUPPORTED']}
    result['tracked_files'] = len(result['files'])
    result['substantive_changes'] = bad
    result['status'] = 'PASS_CONTENT_EQUIVALENT' if not bad else 'BLOCKED'
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    assert not bad, 'Substantive or unsupported content changes: ' + repr(bad)
    return result

if __name__ == '__main__':
    r = Path('/mnt/d/LatentState-assets/directmultistep-reproduction')
    o = r / 'preflight/source-equivalence-20261127-01'
    o.mkdir()
    a = audit_source(r, o / 'wsl-content-audit.json')
    print(json.dumps({'directory': str(o), 'counts': a['counts'], 'tracked_files': a['tracked_files'], 'status': a['status']}))
