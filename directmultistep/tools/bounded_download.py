import concurrent.futures, hashlib, json, os, subprocess, sys, time
from pathlib import Path
R=Path(r'D:\LatentState-assets\directmultistep-reproduction')
name,url,total=sys.argv[1],sys.argv[2],int(sys.argv[3])
p=R/'downloads'/name; parts=R/'preflight/cache'/('parts-'+name); parts.mkdir(parents=True,exist_ok=True)
start=p.stat().st_size if p.exists() else 0
log=R/'preflight/logs'/('ranges-'+name+'.json')
records=[]
def get(r):
 a,b=r; dest=parts/f'{a}-{b}'
 if dest.exists() and dest.stat().st_size==b-a+1:return {'start':a,'end':b,'cached':True,'exit_code':0}
 cmd=['curl.exe','--http1.1','-sS','-L','--connect-timeout','20','--max-time','160','--retry','1','--retry-all-errors','-r',f'{a}-{b}','-D',str(dest)+'.headers','-o',str(dest),url]
 t=time.time(); res=subprocess.run(cmd,capture_output=True,text=True)
 rec={'start':a,'end':b,'command':cmd,'exit_code':res.returncode,'stderr':res.stderr,'seconds':time.time()-t,'bytes':dest.stat().st_size if dest.exists() else 0}
 rec['ok']=res.returncode==0 and rec['bytes']==b-a+1 and f'bytes {a}-{b}/' in Path(str(dest)+'.headers').read_text(errors='replace')
 return rec
try:
 ranges=[(a,min(a+2*1024*1024-1,total-1)) for a in range(start,total,2*1024*1024)]
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
  for rec in pool.map(get,ranges):
   records.append(rec);log.write_text(json.dumps(records,indent=2));print(rec['start'],rec.get('bytes'),rec['exit_code'],flush=True)
 assert all(r.get('ok',r.get('cached',False)) for r in records),'Some ranges failed; retained for bounded resume'
 with p.open('ab') as f:
  for a,b in ranges:
   f.write((parts/f'{a}-{b}').read_bytes())
 assert p.stat().st_size==total
 h=hashlib.sha256(p.read_bytes()).hexdigest()
 (R/'preflight'/(name+'.provenance.json')).write_text(json.dumps({'source':url,'bytes':total,'sha256':h,'exit_code':0},indent=2))
 print('COMPLETE',name,total,h)
except Exception as e:
 print(repr(e));sys.exit(1)
