import ast,hashlib,importlib.metadata,json,os,pickle,platform,re,resource,subprocess,sys,time,traceback
from pathlib import Path
R=Path('/mnt/d/LatentState-assets/directmultistep-reproduction'); O=R/'preflight/run-n1-first-beam5'; O.mkdir(exist_ok=True)
sys.path.insert(0,str(R/'source/src'))
rec={'started':time.time(),'status':'RUNNING','scope':'E0/E1 public implementation single-sample CPU preflight; not paper reproduction','conditions':{'beam':5,'device':'cpu','n_steps':None,'starting_material':None,'max_length':1074,'seed':42,'stock_filter':'NOT ASSESSED: correct stock absent'},'command':sys.argv,'environment_variables':{k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','TMPDIR','PYTHONPATH','PYTHONDONTWRITEBYTECODE']}}
def save(name,data): (O/name).write_text(json.dumps(data,indent=2,default=str))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
try:
 rec['python']=sys.version;rec['platform']=platform.platform();rec['packages']={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}
 rec['source_commit']=subprocess.check_output(['git','-C',str(R/'source'),'rev-parse','HEAD'],text=True).strip()
 rec['source_diff']=subprocess.check_output(['git','-C',str(R/'source'),'diff','--ignore-space-at-eol'],text=True)
 rec['source_diff_note']='Windows git status clean; WSL raw status reports CRLF-only differences; git diff --ignore-space-at-eol is recorded without changing source or git config.'
 rec['adapter_artifacts']={str(p):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in [R/'tools/run_single.py',R/'tools/run_single.sh',R/'tools/install_cpu_local.sh']}
 rec['source_status']=subprocess.check_output(['git','-C',str(R/'source'),'status','--porcelain'],text=True)
 rec['material_inventory']=[{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for base in [R/'preflight/official-data',R/'source/data/configs'] for p in sorted(base.rglob('*')) if p.is_file()]
 save('material-inventory.json',rec['material_inventory'])
 archive=R/'downloads/dms-audit-ac42769d-70db-4b48-9435-5b11c2ff0dbe.tar.gz';assert sha(archive)=='4fc665d7a7f3ece4392282dced7c0fbfac0896d8f7661d238916c2776e47ded1'
 data_path=R/'preflight/official-data/n1_dataset_nperms=1_nsms=1.pkl'; config=R/'source/data/configs/dms_dictionary.yaml'; ckpt=R/'downloads/explorer_xl.ckpt'
 rec['artifacts']={str(p):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in [archive,data_path,config,ckpt,R/'source/src/directmultistep/model/default_configs/explorer_xl_50M.yaml']}
 data=pickle.load(data_path.open('rb'));assert isinstance(data,tuple) and len(data)==4
 audits=[]
 for p in sorted((R/'preflight/official-data').glob('*.pkl')):
  obj=pickle.load(p.open('rb'));audits.append({'path':str(p),'type':type(obj).__name__,'field_lengths':[len(x) for x in obj] if isinstance(obj,tuple) else None})
 rec['data_audit']={'files':audits,'training_validation_split_leakage':'NOT ASSESSED: published split IDs unavailable','correct_n1_stock':'BLOCKED: not present in acquired official-data archive','paper_architecture_equivalence':'NOT ESTABLISHED'}
 save('data-audit.json',rec['data_audit'])
 sample={'dataset':str(data_path),'index':0,'dataset_field_lengths':[len(x) for x in data],'target':data[0][0],'reference_starting_material_not_given':data[1][0],'reference_route':data[2][0],'reference_steps_not_given':data[3][0]};save('input-reference.json',sample)
 import torch
 assert torch.__version__.split('+')[0]=='2.3.0'
 torch.manual_seed(42);torch.set_num_threads(4)
 rec['torch_version']=torch.__version__;rec['cuda_available']=torch.cuda.is_available();rec['torch_threads']=torch.get_num_threads()
 state=torch.load(ckpt,map_location='cpu',weights_only=True)
 save('checkpoint-key-shapes.json',{k:list(v.shape) for k,v in state.items()})
 layers={side:sorted({int(m.group(1)) for k in state for m in [re.search(side+r'\.layers\.(\d+)\.',k)] if m}) for side in ['encoder','decoder']}
 rec['architecture']={'state_dict_layer_indices':layers,'state_dict_layer_counts':{k:len(v) for k,v in layers.items()},'paper_layers':{'encoder':8,'decoder':24},'tag_preset_layers':{'encoder':6,'decoder':24},'note':'No preset modification or strict-load bypass; paper architecture equivalence NOT ESTABLISHED'};save('architecture.json',rec['architecture'])
 print('MILESTONE: checkpoint layer inspection '+json.dumps(rec['architecture']),flush=True)
 from directmultistep.generate import load_model,create_beam_search,prepare_input_tensors
 from directmultistep.utils.dataset import RoutesProcessing
 from directmultistep.utils.post_process import find_valid_paths,find_matching_paths,find_top_n_accuracy,process_path_single,canonicalize_path_string
 model=load_model('explorer XL',R/'downloads');rec['strict_load']='PASS: upstream model.load_state_dict default strict=True';rec['device']=str(next(model.parameters()).device);assert rec['device']=='cpu'
 save('receipt.json',rec)
 print('MILESTONE: upstream strict checkpoint load PASS on CPU; generation starting',flush=True)
 pl,sl,beam=create_beam_search(model,5,config)
 src,steps,prefix=prepare_input_tensors(sample['target'],None,None,RoutesProcessing(metadata_path=config),pl,sl)
 save('input-tensors.json',{'src':src.tolist(),'steps':None,'prefix':prefix.tolist()})
 t=time.time()
 with torch.inference_mode(): raw=beam.decode(src_BC=src,steps_B1=None,path_start_BL=prefix)
 rec['generation_seconds']=time.time()-t;save('raw-candidates-with-scores.json',raw)
 print('MILESTONE: beam decode complete; all raw candidates and scores saved',flush=True)
 safe=[];parse=[]
 for s,score in raw[0]:
  try: ast.literal_eval(s);safe.append((s,score));parse.append({'literal_parse':'PASS'})
  except Exception as e: parse.append({'literal_parse':'FAIL','error':repr(e)})
 save('literal-parse.json',parse)
 valid=find_valid_paths([safe]);save('author-valid-no-stock.json',valid)
 ref=canonicalize_path_string(sample['reference_route'])
 def metrics(paths):
  exact,perm=find_matching_paths(paths,[ref]);return {'denominator':1,'exact_ranks':exact,'permutation_ranks':perm,'exact_top_n_counts':{str(k):sum(r is not None and r<=k for r in exact) for k in [1,2,3,4,5]},'permutation_top_n_counts':{str(k):sum(r is not None and r<=k for r in perm) for k in [1,2,3,4,5]},'exact_top_n_percent':find_top_n_accuracy(exact,[1,2,3,4,5]),'permutation_top_n_percent':find_top_n_accuracy(perm,[1,2,3,4,5]),'stock_filter_applied':False}
 rec['author_valid_metrics']=metrics(valid)
 from directmultistep.generation.eval import ModelEvaluator
 pickle.dump(raw,(O/'all_beam_results_NS2.pkl').open('wb'))
 pickle.dump(valid,(O/'valid_paths_NS2n.pkl').open('wb'))
 rec['official_valid_accuracy']=ModelEvaluator.calculate_valid_paths_accuracy(save_path=O,path_strings=[ref],products=[sample['target']],k_vals=[1,2,3,4,5],save_pickle=True)
 rec['official_processed_accuracy_no_stock']=ModelEvaluator.calculate_processed_paths_accuracy(data_path=R/'source/data',save_path=O,products=[sample['target']],path_strings=[ref],starting_materials=None,eval_ds='n1',k_vals=[1,2,3,4,5],save_pickle=True,check_true_reacs=False,check_stock=False,force_rerun=True)
 save('official-accuracy-no-stock.json',{'valid':rec['official_valid_accuracy'],'processed':rec['official_processed_accuracy_no_stock'],'check_true_reacs':False,'check_stock':False,'stock_status':'BLOCKED: correct n1 stock not acquired'})
 processed=process_path_single(valid,[sample['target']],None,None);save('author-generate-postprocess-no-stock.json',processed);rec['author_generate_postprocess_metrics']=metrics(processed)
 rec['counts']={'raw':len(raw[0]),'safe_literal':len(safe),'author_valid':len(valid[0]),'author_generate_processed':len(processed[0])}
 rec['official_processed_matches_generate']=pickle.load((O/'processed_paths_NS2n_true_reacs=False_stock=False.pkl').open('rb'))==processed
 assert rec['official_processed_matches_generate']
 rec['limitations']=['single sample beam5 is not comparable to paper beam50 full-set metrics','correct n1 stock unavailable: stock-filtered scoring BLOCKED','checkpoint and tag architecture do not establish equivalence with paper Table 5','published training/validation split leakage NOT ASSESSED']
 rec['status']='PASS_PUBLIC_IMPLEMENTATION_PREFLIGHT';rec['exit_code']=0
except Exception as e:
 rec['status']='BLOCKED';rec['error']=repr(e);rec['traceback']=traceback.format_exc();rec['exit_code']=1;traceback.print_exc()
finally:
 rec['finished']=time.time();rec['resource_usage']=list(resource.getrusage(resource.RUSAGE_SELF));rec['resource_usage_fields']=['ru_utime','ru_stime','ru_maxrss_KiB','ru_ixrss','ru_idrss','ru_isrss','ru_minflt','ru_majflt','ru_nswap','ru_inblock','ru_oublock','ru_msgsnd','ru_msgrcv','ru_nsignals','ru_nvcsw','ru_nivcsw'];save('receipt.json',rec);print(json.dumps(rec,indent=2,default=str),flush=True)
sys.exit(rec['exit_code'])
