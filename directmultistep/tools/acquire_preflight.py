import hashlib,json,tarfile,urllib.request,time
from pathlib import Path
R=Path('/mnt/d/LatentState-assets/directmultistep-reproduction')
out=R/'preflight'; rec={'started':time.time()}
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
try:
 p=R/'downloads/dms-audit-ac42769d-70db-4b48-9435-5b11c2ff0dbe.tar.gz'
 rec['archive']={'path':str(p),'bytes':p.stat().st_size,'sha256':digest(p)}
 assert p.stat().st_size==19312315 and rec['archive']['sha256']=='4fc665d7a7f3ece4392282dced7c0fbfac0896d8f7661d238916c2776e47ded1'
 dest=out/'official-data'; dest.mkdir(exist_ok=True)
 with tarfile.open(p) as t:
  ms=t.getmembers()
  for m in ms:
   assert not (m.issym() or m.islnk() or m.isdev()),m.name
   assert (dest/m.name).resolve().is_relative_to(dest.resolve()),m.name
  rec['members']=[{'name':m.name,'bytes':m.size} for m in ms]
  t.extractall(dest,filter='data')
 rec['archive']['verified_and_safely_extracted']=True
 url='https://files.batistalab.com/DirectMultiStep/ckpts/explorer_xl.ckpt'
 p=R/'downloads/explorer_xl.ckpt'
 if not p.exists() or p.stat().st_size!=200679587:
  with urllib.request.urlopen(url,timeout=90) as r,p.open('wb') as f:
   rec['checkpoint_headers']=dict(r.headers)
   while b:=r.read(1024*1024): f.write(b)
 assert p.stat().st_size==200679587
 rec['checkpoint']={'source':url,'path':str(p),'bytes':p.stat().st_size,'sha256':digest(p),'hash_note':'locally computed; no independently published checksum supplied'}
 rec['exit_code']=0
except Exception as e:
 rec['error']=repr(e);rec['exit_code']=1
 raise
finally:
 (out/'acquisition.json').write_text(json.dumps(rec,indent=2))
 print(json.dumps(rec,indent=2))
