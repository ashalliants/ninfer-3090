import sys; sys.path.insert(0,'../..')
import torch
from tools.artifact.reader import Artifact
from tools.artifact.codecs.row_split import dequantize_row_split
a=Artifact.open(r'C:\ninfer-fork\ninfer-3090\models\qwen3_8_27b.ninfer'); b=a.directory.bindings
names=[n for n in b if n.startswith('text/layers/3/')]; print(names)
out=[]
for l in range(3,64,4):
    n=next(x for x in b if x.startswith(f'text/layers/{l}/') and 'attention/output' in x and 'norm' not in x)
    o=a.by_id[b[n]['object']]; W=dequantize_row_split(a.read_object(o.id),o.format,o.shape,dtype=torch.float32)
    if l==3: print(n,o.shape,o.format,W.shape)
    W=W if W.shape[1]==6144 else W.T
    W=W.view(5120,24,256).double(); out.append(torch.einsum('ohi,ohj->hij',W,W))
torch.save(torch.stack(out),'wo.pt'); print(torch.stack(out).diagonal(dim1=-2,dim2=-1).sum(-1)[:, ::6])
