import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import tarfile
import zlib

OLD = Path(r'D:\LatentState-assets\retrostar-reproduction')
NEW = Path(r'D:\LatentState-assets\directmultistep-reproduction')
OUT = NEW / 'receipts'
TEMP = Path(r'<WINDOWS_HOME>\AppData\Local\Temp\dms-audit-ac42769d-70db-4b48-9435-5b11c2ff0dbe.tar.gz')
EXPECTED_SHA = '4fc665d7a7f3ece4392282dced7c0fbfac0896d8f7661d238916c2776e47ded1'
STAMP = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
OUT.mkdir(parents=True, exist_ok=True)
(NEW / 'downloads').mkdir(exist_ok=True)


def save(name, data):
    p = OUT / (STAMP + '-' + name + '.json')
    with p.open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write('\n')
    return str(p)


def hash_stream(f):
    h = hashlib.sha256()
    m = hashlib.md5()
    crc = 0
    n = 0
    while True:
        b = f.read(4 * 1024 * 1024)
        if not b:
            break
        h.update(b)
        m.update(b)
        crc = zlib.crc32(b, crc)
        n += len(b)
    return {'bytes': n, 'sha256': h.hexdigest(), 'md5': m.hexdigest(), 'crc32': f'{crc & 0xffffffff:08x}'}


cache = {}


def record(p):
    p = Path(p)
    key = str(p)
    if key not in cache:
        assert p.is_file() and not p.is_symlink(), key
        a = p.stat()
        with p.open('rb') as f:
            h = hash_stream(f)
        b = p.stat()
        assert (a.st_size, a.st_mtime_ns) == (b.st_size, b.st_mtime_ns), 'Changed during audit: ' + key
        cache[key] = {'path': key, 'bytes': h['bytes'], 'sha256': h['sha256'], 'md5': h['md5'], 'crc32': h['crc32'], 'mtime_ns': b.st_mtime_ns}
    return cache[key].copy()


def files(base):
    result = []
    for directory, dirs, names in os.walk(base, followlinks=False):
        for d in dirs:
            assert not (Path(directory) / d).is_symlink(), 'Symlink directory encountered'
        for name in names:
            result.append(Path(directory) / name)
    return sorted(result)


# Freeze every requested evidence file without modifying old evidence.
protected = []
for name in ('runs', 'receipts', 'source'):
    protected.extend(files(OLD / name))
protected.extend(p for p in OLD.iterdir() if p.is_file())
protected.extend(files(OLD / 'reports'))
protected.extend(files(OLD / 'tools'))
protected = sorted(set(protected))
frozen = [record(p) for p in protected]
freeze_path = save('frozen-evidence', {'root': str(OLD), 'scope': ['runs/**', 'receipts/**', 'source/**', 'root files', 'reports/**', 'tools/**'], 'files': frozen, 'count': len(frozen), 'bytes': sum(r['bytes'] for r in frozen)})
print('Evidence frozen:', len(frozen), flush=True)

archive = OLD / 'downloads' / 'ORIGINAL-inventory.csv.gz'
receipt = json.loads((OLD / 'receipts/inventory-download-verification.json').read_text(encoding='utf-8'))
compressed = record(archive)
for k, v in receipt['compressed'].items():
    assert compressed[k] == v, ('archive mismatch', k)
with gzip.open(archive, 'rb') as f:
    extracted = hash_stream(f)
csv = record(OLD / 'source/dataset/origin_dict.csv')
for k, v in receipt['extracted'].items():
    assert extracted[k] == v == csv[k], ('CSV mismatch', k)
checks = {'gzip': compressed, 'gzip_fully_decompressed_crc_checked': True, 'decompressed': extracted, 'source_csv': csv, 'matches_original_receipt': True, 'original_zip_cryptographic_identity_not_established': True}
print('Gzip decompression and final CSV hashes verified', flush=True)

# Verify and copy the requested audit archive; never remove the temporary original.
temp_record = record(TEMP)
assert temp_record['bytes'] == 19312315 and temp_record['sha256'] == EXPECTED_SHA
copy = NEW / 'downloads' / TEMP.name
if copy.exists():
    assert record(copy)['sha256'] == EXPECTED_SHA
else:
    with TEMP.open('rb') as src, copy.open('xb') as dest:
        shutil.copyfileobj(src, dest)
copy_record = record(copy)
assert copy_record['bytes'] == 19312315 and copy_record['sha256'] == EXPECTED_SHA
members = []
with tarfile.open(copy, 'r:gz') as tf:
    for member in tf:
        r = {'name': member.name, 'bytes': member.size, 'type': member.type.decode('ascii', errors='replace'), 'linkname': member.linkname}
        if member.isfile():
            with tf.extractfile(member) as stream:
                r.update(hash_stream(stream))
        members.append(r)
# Ensure the whole gzip stream, including trailer, is read even after TAR EOF.
with gzip.open(copy, 'rb') as f:
    tar_stream = hash_stream(f)
archive_path = save('audit-archive-verification', {'temporary_original': temp_record, 'retained_temporary_original': True, 'copy': copy_record, 'gzip_stream': tar_stream, 'member_count': len(members), 'members': members, 'extracted_to_filesystem': False, 'executed_archive_content': False})
print('Audit archive copied and listed:', len(members), flush=True)

candidate_paths = [OLD / 'downloads/ORIGINAL-inventory.csv.gz.part']
for directory in ('downloads/inventory-ranges', 'download-chunks', '__pycache__'):
    candidate_paths.extend(files(OLD / directory))
candidates = []
allowed = []
retained = []


def decision(p, safe, reason, evidence=None):
    r = record(p)
    r.update({'group': str(p.parent.relative_to(OLD)), 'deletable': safe, 'reason': reason})
    if evidence is not None:
        r['verification'] = evidence
    candidates.append(r)
    (allowed if safe else retained).append(r)


# Byte-level comparison of each prefix/range/failed partial to the final gzip.
with archive.open('rb') as final:
    for p in candidate_paths:
        rel = p.relative_to(OLD)
        if str(rel).startswith('downloads'):
            if p.suffix == '.json':
                decision(p, False, '独有下载请求/Content-Range/重试/来源元数据，最终数据文件不能替代；保留原旁车收据。')
                continue
            if p.name == 'ORIGINAL-inventory.csv.gz.part':
                start = 0
                expected_size = p.stat().st_size
                meta = None
            else:
                match = re.match(r'^(\d+)-(\d+)', p.name)
                if not match:
                    decision(p, False, '未知分片命名，无法证明被最终资产替代。')
                    continue
                start, end = map(int, match.groups())
                expected_size = end - start + 1
                meta = None
                if p.suffix == '.range':
                    sidecar = p.with_suffix('.json')
                    if sidecar.exists():
                        meta = json.loads(sidecar.read_text(encoding='utf-8'))
            data = p.read_bytes()
            final.seek(start)
            equal = final.read(len(data)) == data
            shape_ok = 0 < len(data) <= expected_size and start + len(data) <= compressed['bytes']
            meta_ok = True
            if meta is not None:
                meta_ok = meta['start'] == start and meta['end'] == end and meta['bytes'] == len(data) and meta['sha256'] == record(p)['sha256']
                shape_ok = shape_ok and len(data) == expected_size
            safe = equal and shape_ok and meta_ok
            decision(p, safe, '与已完整核验最终 gzip 对应区间逐字节相同；原下载收据和旁车 JSON 保留。' if safe else '分片与最终 gzip 不一致或范围/旁车校验不通过，可能含独有信息。', {'start': start, 'end_inclusive': start + len(data) - 1, 'byte_identical': equal, 'metadata_matches': meta_ok, 'replacement': str(archive)})

# Template compressed chunks can be proven against the original-source final file.
template_dir = OLD / 'download-chunks/template_rules_1.dat'
template_parts = sorted(files(template_dir), key=lambda p: int(p.name))
template_check = {'verified': False}
if template_parts:
    start = 592511625
    expected_compressed_size = 14272396
    contiguous = all(int(p.name) == start + sum(q.stat().st_size for q in template_parts[:i]) for i, p in enumerate(template_parts))
    dec = zlib.decompressobj(-15)
    h = hashlib.sha256()
    n = 0
    for p in template_parts:
        b = dec.decompress(p.read_bytes())
        h.update(b)
        n += len(b)
    b = dec.flush()
    h.update(b)
    n += len(b)
    template_final = record(OLD / 'source/one_step_model/template_rules_1.dat')
    ok = contiguous and sum(p.stat().st_size for p in template_parts) == expected_compressed_size and dec.eof and not dec.unused_data and h.hexdigest() == template_final['sha256'] and n == template_final['bytes']
    template_check = {'verified': ok, 'contiguous_original_zip_range': contiguous, 'raw_deflate_eof': dec.eof, 'decompressed_bytes': n, 'decompressed_sha256': h.hexdigest(), 'replacement': template_final['path'], 'original_zip_entry_offset': 592511532, 'compressed_data_start': start, 'compressed_bytes': expected_compressed_size}
    for p in template_parts:
        decision(p, ok, '原 ZIP 完整连续压缩数据流解压 SHA256 与最终模板一致；原 ZIP 参数和获取脚本另行冻结。' if ok else '未能证明原 ZIP 分块与最终模板一致。', template_check)

for p in candidate_paths:
    if p.parent == template_dir or str(p.relative_to(OLD)).startswith('downloads'):
        continue
    if p.parent == OLD / '__pycache__':
        source = OLD / (p.name.split('.cpython-')[0] + '.py')
        header = p.read_bytes()[:16]
        flags = struct.unpack('<I', header[4:8])[0] if len(header) == 16 else -1
        source_record = record(source) if source.exists() else None
        matches = False
        detail = {'source': str(source), 'flags': flags, 'executed_bytecode': False}
        if source_record and flags == 0:
            ts, size = struct.unpack('<II', header[8:16])
            matches = ts == (int(source.stat().st_mtime) & 0xffffffff) and size == source.stat().st_size
            detail.update({'header_timestamp': ts, 'header_source_size': size, 'timestamp_and_size_match': matches})
        decision(p, matches, '根源脚本存在，缓存头记录的源文件时间戳和大小均匹配，可由对应 Python 重建；未执行字节码。' if matches else '缓存头不能确认对应当前源脚本，可能包含独有旧版本字节码，暂保留。', detail)
    elif p.parent == OLD / 'download-chunks/origin_dict.csv':
        decision(p, False, '仅保留的原 Dropbox ZIP 部分压缩区间；最终 CSV 来自另一个镜像 gzip，仅大小/CRC32与原 ZIP 条目匹配，不能证明原包密码学一致；保留独有原包证据。', {'replacement_candidate': str(OLD / 'source/dataset/origin_dict.csv'), 'original_zip_cryptographic_identity_established': False})
    else:
        decision(p, False, '未识别的候选文件，无法证明可替代。')

assert len(candidates) == len(candidate_paths), (len(candidates), len(candidate_paths))

# Snapshot reference-bearing original scripts and receipts; no execution.
reference_roots = [Path(r'<WINDOWS_HOME>\AppData\Local\Temp\retrostar-audit')]
reference_files = [p for p in protected if p.suffix.lower() in ('.py', '.sh', '.md', '.json', '.yml', '.log', '.txt') and p.stat().st_size < 10 * 1024 * 1024]
reference_files.extend(p for base in reference_roots for p in base.glob('*.py'))
reference_files.extend([Path(r'<WINDOWS_HOME>\workspace\LatentState\RetroStar复现审查证据.json'), Path(r'<WINDOWS_HOME>\workspace\LatentState\RetroStar复现执行进展.json')])
references = []
external_snapshots = []
needles = ('download-chunks', 'inventory-ranges', 'ORIGINAL-inventory', '__pycache__')
for p in sorted(set(reference_files)):
    text = p.read_text(encoding='utf-8', errors='replace')
    hits = [{'line': i, 'text': line} for i, line in enumerate(text.splitlines(), 1) if any(needle in line for needle in needles)]
    is_external_evidence = p not in protected and (hits or p.name.startswith('RetroStar'))
    if hits or is_external_evidence:
        r = record(p)
        references.append({'file': r, 'hits': hits, 'role': 'historical_download_or_audit_reference_not_live_planning_input' if hits else 'original_zip_metadata_evidence'})
        if is_external_evidence:
            target_dir = OUT / (STAMP + '-reference-snapshots')
            target_dir.mkdir(exist_ok=True)
            dest = target_dir / p.name
            with p.open('rb') as src, dest.open('xb') as dst:
                shutil.copyfileobj(src, dst)
            dest_record = record(dest)
            assert dest_record['sha256'] == r['sha256']
            external_snapshots.append({'source': r, 'copy': dest_record})
reference_path = save('reference-review', {'references': references, 'external_snapshots': external_snapshots, 'final_template_verification': template_check, 'policy': '保留原始收据和独有旁车元数据；历史下载工具的引用不是仍需旧下载片段的运行依赖。'})

# Confirm none of the old evidence or candidate files changed throughout the audit.
for r in frozen + candidates:
    p = Path(r['path'])
    stat = p.stat()
    assert stat.st_size == r['bytes'] and stat.st_mtime_ns == r['mtime_ns'], 'Old evidence changed: ' + str(p)


def groups(records):
    summary = {}
    for r in records:
        key = r['group']
        value = summary.setdefault(key, {'count': 0, 'bytes': 0})
        value['count'] += 1
        value['bytes'] += r['bytes']
    return summary


allowed_path = save('deletable-absolute-paths', [r['path'] for r in allowed])
retained_path = save('retain-reasons', {'files': retained, 'groups': groups(retained), 'count': len(retained), 'bytes': sum(r['bytes'] for r in retained)})
minimal = [r for r in allowed if r['group'] == '__pycache__' or r['path'].endswith('ORIGINAL-inventory.csv.gz.part')]
minimal_path = save('minimal-unambiguous-delete-paths', [r['path'] for r in minimal])
manifest = {'created_utc': STAMP, 'old_root': str(OLD), 'new_root': str(NEW), 'deleted_files': 0, 'excluded_shared_assets': ['mamba/**', 'env-py37/**', 'WSL shared assets'], 'freeze_manifest': freeze_path, 'verification': checks, 'audit_archive_receipt': archive_path, 'reference_review': reference_path, 'candidates': candidates, 'candidate_count': len(candidates), 'candidate_bytes': sum(r['bytes'] for r in candidates), 'deletable_count': len(allowed), 'deletable_bytes': sum(r['bytes'] for r in allowed), 'deletable_groups': groups(allowed), 'retained_count': len(retained), 'retained_bytes': sum(r['bytes'] for r in retained), 'retained_groups': groups(retained), 'deletable_absolute_paths': allowed_path, 'retain_reasons': retained_path, 'minimal_unambiguous_delete_paths': minimal_path, 'minimal_count': len(minimal), 'minimal_bytes': sum(r['bytes'] for r in minimal), 'old_file_size_and_mtime_unchanged_at_end': True, 'deletion_requires_parent_DeleteFile': True}
manifest_path = save('precleanup-manifest', manifest)
summary = {k: manifest[k] for k in ('candidate_count', 'candidate_bytes', 'deletable_count', 'deletable_bytes', 'deletable_groups', 'retained_count', 'retained_bytes', 'retained_groups', 'minimal_count', 'minimal_bytes')}
summary.update({'manifest': manifest_path, 'freeze_manifest': freeze_path, 'deletable_paths': allowed_path, 'retain_reasons': retained_path, 'minimal_paths': minimal_path, 'reference_review': reference_path, 'audit_archive_receipt': archive_path, 'archive_copy': str(copy), 'frozen_count': len(frozen), 'frozen_bytes': sum(r['bytes'] for r in frozen)})
summary_path = save('summary', summary)
print(json.dumps({'summary_path': summary_path, **summary}, ensure_ascii=False, indent=2), flush=True)
