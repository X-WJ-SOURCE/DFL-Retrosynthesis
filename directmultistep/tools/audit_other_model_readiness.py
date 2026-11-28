import concurrent.futures
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import urllib.error
import urllib.request

ROOT = Path(r'D:\LatentState-assets\directmultistep-reproduction')
SOURCE = ROOT / 'source'
DATE = '20261127'
FILES = ['flash.ckpt', 'flex.ckpt', 'deep.ckpt', 'wide.ckpt', 'explorer.ckpt', 'explorer_xl.ckpt', 'flash_20.ckpt']
BASE = 'https://files.batistalab.com/DirectMultiStep/ckpts/'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def probe(name):
    url = BASE + name
    row = {'file': name, 'url': url, 'method': 'HEAD', 'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'timeout_seconds': 15, 'response_body_bytes_read': 0}
    try:
        request = urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'DirectMultiStep-readiness-audit/1.0'})
        with urllib.request.urlopen(request, timeout=15) as response:
            row.update(status=response.status, final_url=response.url, headers=dict(response.headers.items()))
    except urllib.error.HTTPError as error:
        row.update(status=error.code, final_url=error.url, headers=dict(error.headers.items()), error=str(error))
        error.close()
    except Exception as error:
        row.update(status=None, error=type(error).__name__ + ': ' + str(error))
    row['head_gate'] = 'PASS' if row['status'] in (200, 206) else 'PARTIAL'
    row['limitation'] = 'HEAD only: no checkpoint content, tensor layout, hash or publication identity verified; failure is not proof of nonexistence.'
    return row

def preset(name):
    path = SOURCE / 'src/directmultistep/model/default_configs' / (name + '.yaml')
    result = {}
    section = None
    for line in path.read_text().splitlines():
        if not line.startswith(' '):
            section = line.rstrip(':')
            result[section] = {}
        else:
            key, value = line.strip().split(': ', 1)
            result[section][key] = json.loads(value) if value in ('true', 'false') or re.fullmatch(r'\d+(\.\d+)?', value) else value
    return result

with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    network = list(pool.map(probe, FILES))
network_path = ROOT / 'receipts' / (DATE + '-other-model-head-evidence.json')
network_path.write_text(json.dumps({'scope': 'Exactly seven official download_files.sh checkpoint URLs; one HEAD each, no GET, no directory enumeration, no retry.', 'requests': network}, indent=2), encoding='utf-8')
head = {row['file']: row for row in network}
transcription = json.loads((ROOT / 'receipts/20261126-tables3-4-transcription.json').read_text(encoding='utf-8'))
specs = [
    ('Flash', '10M', 'flash_10M', 'flash.ckpt', 6, 6, 1, 1, [5, 6], 46),
    ('Explorer', '19M', 'explorer_19M', 'explorer.ckpt', 6, 6, 3, 2, [3, 4], 18),
    ('Flex (Mono)', '19M', 'flex_20M', 'flex.ckpt', 6, 6, 3, 1, [8], 20),
    ('Flex (Duo)', '19M', 'flex_20M', 'flex.ckpt', 6, 6, 3, 2, [9, 10], 20),
    ('Deep', '41M', 'deep_40M', 'deep.ckpt', 12, 36, 1, 1, [2], 47),
    ('Wide', '38M', 'wide_40M', 'wide.ckpt', 12, 12, 3, 2, [7], 31),
    ('Explorer XL', '50M', 'explorer_xl_50M', 'explorer_xl.ckpt', 8, 24, 3, 2, [1], 16),
    ('Flash-20 source-only', None, 'flash_20M', 'flash_20.ckpt', None, None, None, None, [], 31),
]
matrix = []
for name, size, config, ckpt, enc, dec, experts, active, rows, epoch in specs:
    cfg = preset(config)
    e, d = cfg['encoder'], cfg['decoder']
    architecture_gate = 'PARTIAL' if not rows else ('PASS' if (e['n_layers'], d['n_layers'], e['hid_dim'], d['hid_dim'], e['ff_mult'], d['ff_mult'], e.get('n_experts', 1), d.get('n_experts', 1)) == (enc, dec, 256, 256, 3, 3, experts, experts) else 'BLOCKED')
    conditions = [{key: value for key, value in row.items() if key in ('row', 'steps', 'sm_train', 'sm_gen')} for row in transcription['dms_rows'] if row['row'] in rows]
    matrix.append({
        'model': name, 'published_size_label': size, 'source_preset': config, 'checkpoint_filename': ckpt,
        'published_table5': None if not rows else {'encoder_layers': enc, 'decoder_layers': dec, 'hidden_dimension': 256, 'ff_multiplier': 3, 'total_experts': experts, 'active_experts_training': 1 if experts == 1 else 2, 'active_experts_generation': active},
        'source_preset_contents': cfg,
        'architecture_gate': architecture_gate,
        'architecture_gate_scope': 'Only Table5 stated dimensions/layers/expert count versus preset, not checkpoint tensor verification or full publication equivalence.',
        'main_table_conditions': conditions,
        'input_condition_gate': 'PASS' if rows else 'PARTIAL',
        'official_download_claim_gate': 'PASS',
        'head_gate': head[ckpt]['head_gate'], 'head_http_status': head[ckpt]['status'], 'checkpoint_url': BASE + ckpt,
        'paper_figures_epoch_label': epoch, 'epoch_label_limitation': 'Figure script label, not proof that downloadable checkpoint has this epoch or generated the publication scores.',
        'checkpoint_tensor_gate': 'BLOCKED' if ckpt == 'explorer_xl.ckpt' else 'PARTIAL',
        'exact_publication_checkpoint_gate': 'BLOCKED' if ckpt == 'explorer_xl.ckpt' else 'PARTIAL',
        'overall_readiness': 'BLOCKED' if not rows or architecture_gate == 'BLOCKED' else 'PARTIAL',
        'name_vs_architecture_note': 'Source 20M/40M suffix and paper 19M/41M/38M are labels, not themselves proof of differing tensors. Static Table5 comparison is separate. Flash20 really is 12/12 versus published Flash6/6 and has no separate Tables3/4 row.' if config in ('flex_20M', 'deep_40M', 'wide_40M', 'flash_20M') else None,
        'required_runtime_adjustment': 'Flex Mono must explicitly use encoder/decoder top_k=1; preset and generic loader default to 2. Training remains 2, do not relabel as a different checkpoint.' if name == 'Flex (Mono)' else None,
        'citations': ['paper/author-copy-extracted/pages/page_0010.txt:96-106 (published p3912 Table5)', 'paper/table5-alignment-audit-20261126.png', 'paper/tables3-4.png (published p3906)', 'receipts/20261126-tables3-4-transcription.json', 'source/src/directmultistep/model/default_configs/' + config + '.yaml', 'source/src/directmultistep/generate.py:14-32', 'source/download_files.sh', 'source/use-examples/paper-figures.py:90-102', 'receipts/' + network_path.name]
    })
refs = [ROOT / 'DirectMultiStep复现方案.md', ROOT / 'paper/table5-alignment-audit-20261126.png', ROOT / 'paper/tables3-4.png', ROOT / 'paper/author-copy-extracted/pages/page_0010.txt', ROOT / 'receipts/20261126-tables3-4-transcription.json', ROOT / 'receipts/20261125-weight-url-probes.json', SOURCE / 'README.md', SOURCE / 'download_files.sh', SOURCE / 'src/directmultistep/generate.py', SOURCE / 'src/directmultistep/model/factory.py', SOURCE / 'use-examples/paper-figures.py']
refs.extend(sorted((SOURCE / 'src/directmultistep/model/default_configs').glob('*.yaml')))
audit = {
    'date': '2026-11-27', 'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'source_commit': subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip(),
    'source_worktree_porcelain': subprocess.check_output(['git', '-C', str(SOURCE), 'status', '--porcelain'], text=True),
    'scope': 'Read-only fixed source, existing official publication extraction/images, bounded checkpoint HEADs. No weights downloaded, no model instantiated, no training/inference, no formal plan changed.',
    'gate_legend': {'PASS': 'Evidence supports this specifically scoped claim only.', 'PARTIAL': 'Some evidence exists but content/identity/protocol not fully verified.', 'BLOCKED': 'Known discrepancy or no published target prevents strict published-equivalent execution.'},
    'matrix': matrix,
    'summary': {
        'only_xl_has_public_weight_evidence': False,
        'official_advertised_checkpoint_count': 7,
        'current_head_success_count': sum(row['head_gate'] == 'PASS' for row in network),
        'historical_probe': 'receipts/20261125-weight-url-probes.json reports HTTP206 and 16-byte ranges for all seven named URLs; historical not current HEAD proof.',
        'static_architecture_pass_variants': [row['model'] for row in matrix if row['architecture_gate'] == 'PASS'],
        'formal_small_sample_unit_ready_now': False,
        'engineering_small_sample_ready_now': False,
        'reason': 'Non-XL weights were not acquired or content-verified here. Static matching and a successful HEAD do not establish exact published checkpoint identity. XL remains 8/24 versus 6/24 BLOCKED.',
        'next_independent_unit': 'With explicit acquisition approval, Flash10M is smallest advertised candidate (38MB; prior range total39498716 bytes), followed by Explorer19M (74MB; prior77464931). Acquire official named artifact with provenance/hash, inspect tensor architecture and strict load without silent adaptation; obtain authoritative checkpoint-to-publication/condition mapping before any published-equivalent sample inference.',
        'suggested_flash_conditions': {'main_table_rows': [5, 6], 'training_sm': True, 'step_count': True, 'generation_sm_options': [True, False], 'preset': 'flash_10M', 'layers': [6, 6]},
        'suggested_explorer_conditions': {'main_table_rows': [3, 4], 'training_sm': True, 'step_count': False, 'generation_sm_options': [True, False], 'preset': 'explorer_19M', 'layers': [6, 6], 'active_experts': [2, 2]},
        'minimal_unlock_evaluation': ['Authorized acquisition of Flash or Explorer exact official checkpoint, provenance and SHA256; strict tensor/config verification.', 'Authoritative publication result/epoch/input-condition mapping for the acquired artifact, or equally auditable release evidence; do not infer this from filename, byte length or figure-script epoch.', 'Before numeric comparison independently recheck table scores, freeze full beam50, stock, exact/permutation ranking and denominator protocol; a beam5 single sample is engineering only.'],
        'minimal_unlock_training': ['Actual publication train/val partitions or authoritative route-ID manifests/hashes and no-SM augmentation/dedup/partition rules.', 'Resolve precise training configuration/checkpoint selection and resources; independent process truncation is not the actual training call path.'],
        'xl_unlock': 'Author clarification or exact 8/24 checkpoint/config and auditable published-results mapping; do not change preset, ignore tensor keys or adopt public6/24 as strict publication equivalence.'
    },
    'transcription_scope': 'Input booleans/model names checked against existing Tables3/4 image; numerical score arrays reused only as source references, not newly independently certified.',
    'evidence_sha256': [{'path': str(path.relative_to(ROOT)), 'sha256': sha(path)} for path in refs],
    'network_evidence': str(network_path.relative_to(ROOT)),
}
output = ROOT / 'receipts' / (DATE + '-other-model-readiness-audit.json')
output.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'output': str(output), 'head_results': [{'file': row['file'], 'status': row['status']} for row in network], 'overall': {row['model']: row['overall_readiness'] for row in matrix}}, ensure_ascii=False, indent=2))
