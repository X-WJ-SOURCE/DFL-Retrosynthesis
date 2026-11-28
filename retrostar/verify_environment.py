import sys,json,platform,pathlib,os
root=pathlib.Path('/mnt/d/LatentState-assets/retrostar-reproduction')
for p in [root/'source',root/'source/retro_star/packages/mlp_retrosyn',root/'source/retro_star/packages/rdchiral']:
    sys.path.insert(0,str(p))
import torch,numpy,pandas,rdkit,networkx,graphviz,rdchiral
from rdkit import Chem
from mlp_retrosyn.mlp_policies import preprocess
assert sys.version_info[:3]==(3,7,9)
assert torch.__version__.split('+')[0]=='1.7.1.post2'
assert rdkit.__version__=='2020.09.1'
assert numpy.__version__=='1.19.5' and pandas.__version__=='1.1.5'
assert str(root/'source/retro_star/packages/rdchiral') in rdchiral.__file__
assert Chem.MolFromSmiles('CCO') is not None
assert preprocess('CCO',2048).shape==(2048,)
x=torch.tensor([1.,2.]); assert float(x.sum())==3.
result={'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'rdkit':rdkit.__version__,'numpy':numpy.__version__,'pandas':pandas.__version__,'rdchiral_path':rdchiral.__file__,'torch_threads':torch.get_num_threads(),'status':'imports and tiny tensor/fingerprint operations passed; models not loaded'}
(root/'receipts/environment-check.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
