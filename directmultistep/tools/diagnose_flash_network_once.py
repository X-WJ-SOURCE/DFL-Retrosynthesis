import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

R = Path(r'D:\LatentState-assets\directmultistep-reproduction')
O = R / 'preflight/flash10m-n1-index0-beam5-20261127-engineering-02'
rec = {'started_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'At most one HEAD per curl client, no body GET, no retries, no TLS bypass, no URL guessing.', 'probes': []}
url = 'https://files.batistalab.com/DirectMultiStep/ckpts/flash.ckpt'
for client in [['curl.exe'], ['wsl', '-d', 'Ubuntu', '--', 'curl']]:
    command = client + ['--head', '--silent', '--show-error', '--connect-timeout', '15', '--max-time', '30', '--retry', '0', url]
    try:
        p = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=40)
        rec['probes'].append({'argv': command, 'exit_code': p.returncode, 'stdout': p.stdout.decode('utf-8', 'replace'), 'stderr': p.stderr.decode('utf-8', 'replace')})
    except subprocess.TimeoutExpired:
        rec['probes'].append({'argv': command, 'error': 'bounded 40s subprocess timeout'})
rec['finished_utc'] = datetime.now(timezone.utc).isoformat()
(O / 'network-diagnostic.json').write_text(json.dumps(rec, indent=2), encoding='utf-8')
print(json.dumps(rec, indent=2))
