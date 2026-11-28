import hashlib,json,pickle,subprocess,sys,time,traceback,zipfile
from pathlib import Path
R=Path('/mnt/d/LatentState-assets/directmultistep-reproduction')
rec={'started':time.time(),'command':sys.argv,'scope':'E0 material audit, no inference and no paper metric claim','stock_status':'BLOCKED: correct n1/n5 inventories not acquired','split_leakage_status':'NOT ASSESSED: published train/validation split identifiers unavailable'}
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
try:
 rec['source_commit']=subprocess.check_output(['git','-C',str(R/'source'),'rev-parse','HEAD'],text=True).strip()
 rec['source_status']=subprocess.check_output(['git','-C',str(R/'source'),'status','--porcelain'],text=True)
 rec['artifacts']=[{'path':str(p),'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted((R/'downloads').glob('*')) if p.is_file()]
 wheel=R/'downloads/torch-2.3.0+cpu-cp311-cp311-linux_x86_64.whl'
 with zipfile.ZipFile(wheel) as z:rec['wheel_zip_integrity_bad_member']=z.testzip()
 rec['datasets']=[]
 for p in sorted((R/'preflight/official-data').glob('*.pkl')):
  obj=pickle.load(p.open('rb'))
  row={'path':str(p),'type':type(obj).__name__,'fields':[{'type':type(x).__name__,'length':len(x)} for x in obj]}
  if 'n1_dataset_' in p.name:row['first_sample']=[x[0] for x in obj]
  rec['datasets'].append(row)
 rec['exit_code']=0
except Exception as e:
 rec.update(exit_code=1,error=repr(e),traceback=traceback.format_exc());traceback.print_exc()
finally:
 rec['finished']=time.time();(R/'receipts/20261126-e0-material-audit.json').write_text(json.dumps(rec,indent=2,default=str));print(json.dumps(rec,indent=2,default=str))
sys.exit(rec['exit_code'])
