import pathlib,json,hashlib
root=pathlib.Path(__file__).resolve().parent
receipt=json.loads((root/'receipts/source-receipt.json').read_text())
bad=[]
for record in receipt['files']:
    actual=hashlib.sha256((root/'source'/record['path']).read_bytes()).hexdigest()
    if actual!=record['sha256']: bad.append(record['path'])
print(json.dumps({'files_checked':len(receipt['files']),'mismatches':bad}))
assert not bad
