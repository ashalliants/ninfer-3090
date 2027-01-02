"""Glimmer: 52 layers, 2 KV heads of 128, 16 query heads each, sliding window 2048 on most layers, k8i4 today."""
import sys; sys.path.insert(0,'../..')
import torch, numpy as np, struct, os, time
import kvx
from kvx import Head, LV, dev
D,KH,NH,L,WIN=128,2,32,52,4095; GH=NH//KH; SC=3.869999885559082/128**.5
I=torch.eye(D,device=dev,dtype=torch.float64)
def had():
    h=torch.ones(1,1,device=dev,dtype=torch.float64)
    while h.shape[0]<D: h=torch.cat([torch.cat([h,h],1),torch.cat([h,-h],1)],0)
    return h/D**.5
H=had(); full=[l%4==3 for l in range(L)]
def load(d,l,n,heads):
    a=np.memmap(f"{d}/{n}{l}.bf16",dtype=np.uint16,mode="r"); return torch.from_numpy(np.array(a).view(np.int16)).view(torch.bfloat16).view(-1,heads,D)
def attend(q,k,v,rows,l):
    s=torch.einsum("qhd,kd->hqk",q[rows].float(),k)*SC; c=torch.arange(k.shape[0],device=dev)[None,None]; r=rows[None,:,None]
    bad=c>r
    if not full[l]: bad=bad|(c<=r-2048)
    p=s.masked_fill_(bad,-1e30).softmax(-1); return p,torch.einsum("hqk,kd->hqd",p,v)
def outputs():
    from tools.artifact.reader import Artifact
    from tools.artifact.codecs.ggml_blocks import decode_ggml_blocks
    a=Artifact.open(r'C:\ninfer-fork\ninfer-3090\models\glimmer15-vision.ninfer'); b=a.directory.bindings; out=[]
    for l in range(L):
        o=a.by_id[b[f'text/layers/{l}/attention/output']['object']]; W=torch.as_tensor(np.array(decode_ggml_blocks(a.read_object(o.id),o.format,o.shape))).float().to(dev).view(6656,4096)
        n=a.by_id[b[f'text/layers/{l}/attention_output_norm']['object']]; w=torch.from_numpy(np.frombuffer(a.read_object(n.id),np.int16).copy()).view(torch.bfloat16).float().to(dev)
        W=(W*w[:,None]).view(6656,NH,D).double(); out.append(torch.einsum('ohi,ohj->hij',W,W).cpu())
    return torch.stack(out)
def cov(x,w):
    x=x.double(); w=w.double()/w.double().sum(); m=(w[:,None]*x).sum(0); y=x-m; return m.float(),(y*w[:,None]).T@y
def half(C,M,mean,kind,ridge=1e-3):
    M=M+ridge*M.diagonal().mean()*I; C=C+ridge*C.diagonal().mean()*I; e,U=torch.linalg.eigh(M); S=(U*e.sqrt())@U.T; Si=(U/e.sqrt())@U.T
    lam,V=torch.linalg.eigh(S@C@S); lam=lam.clamp_min(lam.max()*1e-6); w=lam**-.25; return make(H@(w[:,None]*(V.T@S)),(Si@V/w[None])@H.T,mean,kind)
def make(enc,dec,mean,kind):
    b,n,m={"int8":(8,64,1),"int4":(4,32,1),"lloyd4":(4,64,0),"lloyd4x32":(4,32,0)}[kind]; return Head(mean,enc,dec,torch.full((D,),b,device=dev),torch.arange(D,device=dev)//n,torch.ones(D,device=dev),[m]*(D//n))
def save(path,c):
    lv=np.zeros((7,32),np.float32)
    for b in range(1,7): lv[b,:len(LV[b])]=LV[b]
    pad=lambda t,ty:np.pad(t.cpu().numpy(),[(0,256-D)]*t.ndim).astype(ty).tobytes()
    with open(path,"wb") as f:
        f.write(struct.pack("<2i",L,KH)); f.write(lv.tobytes())
        for layer in c:
            for side in layer:
                for h in side:
                    f.write(struct.pack("<2i32i",D,len(h.mode),*(h.mode+[0]*32)[:32])); [f.write(pad(t,ty)) for t,ty in ((h.bits,np.int32),(h.group,np.int32),(h.sigma,np.float32),(h.mean,np.float32),(h.enc,np.float32),(h.dec,np.float32))]
if __name__=="__main__":
    t0=time.time(); G=outputs(); print("weights",G.shape,f"{time.time()-t0:.0f}s",flush=True); torch.manual_seed(0); zero=torch.zeros(D,device=dev)
    A={n:[] for n in ("g-k8i4","g-h84","g-rotk","g-L64","g-L32","g-rL64","g-h8L")}; rep=[]
    for l in range(L):
        K,V,Q,g=(load("dump-g",l,n,h) for n,h in (("k",KH),("v",KH),("q",NH),("g",NH))); row={n:[[],[]] for n in A}; gains=[]
        for h in range(KH):
            kc,vc=K[:,h].to(dev).float(),V[:,h].to(dev).float(); wk=torch.zeros(len(kc),device=dev); wv=wk.clone(); pw=torch.zeros(GH,device=dev,dtype=torch.float64); ws=range(len(kc)//WIN)
            for i in ws:
                z=slice(i*WIN,(i+1)*WIN); rows=torch.randint(64,WIN,(96,),device=dev); p,_=attend(Q[z,GH*h:GH*h+GH].to(dev),kc[z],vc[z],rows,l)
                wv[z]=p.pow(2).sum((0,1)); wk[z]=(p*(1-p)).pow(2).sum((0,1)); pw+=p.double().pow(2).sum(-1).mean(-1)/len(ws)
            fl=lambda w:w/w.mean()*.5+.5; mk,Ck=cov(kc,fl(wk)); mv,Cv=cov(vc,fl(wv)); Mv=torch.zeros_like(I); Mq=Mv.clone()
            for j in range(GH):
                x=torch.sigmoid(g[::3,GH*h+j].to(dev).float()).double(); M=G[l,GH*h+j].to(dev)*(x.T@x/len(x)); Mv+=pw[j]*M; q=Q[::3,GH*h+j].to(dev).double(); Mq+=float((M*Cv).sum())*(q.T@q)/len(q)
            lam=lambda C,M:float((torch.linalg.eigvals(C@M).real.clamp_min(0).sqrt().sum())**2)/D
            gains.append((lam(Ck,Mq)/float(Mq.diagonal().sum()*(kc.double()**2).sum(1).mean()/D),lam(Cv,Mv)/float(Mv.diagonal().sum()*(vc.double()**2).sum(1).mean()/D)))
            for n,(a,b) in {"g-k8i4":(make(I,I,zero,"int8"),make(H,H,zero,"int4")),"g-rotk":(make(H,H,zero,"int8"),make(H,H,zero,"int4")),"g-h84":(half(Ck,Mq,mk,"int8"),half(Cv,Mv,mv,"int4")),"g-L64":(make(H,H,zero,"int8"),half(Cv,Mv,mv,"lloyd4")),"g-L32":(make(H,H,zero,"int8"),half(Cv,Mv,mv,"lloyd4x32")),"g-rL64":(make(I,I,zero,"int8"),make(H,H,zero,"lloyd4")),"g-h8L":(half(Ck,Mq,mk,"int8"),half(Cv,Mv,mv,"lloyd4"))}.items(): row[n][0].append(a); row[n][1].append(b)
        for n in A: A[n].append(row[n])
        rep.append(np.mean(gains,0))
    print("predicted error vs rotated: K",np.round([r[0] for r in rep],2).tolist(),"V",np.round([r[1] for r in rep],2).tolist())
    for n in A: save(f"sim-{n}.bin",A[n])
    print(f"{time.time()-t0:.0f}s")
