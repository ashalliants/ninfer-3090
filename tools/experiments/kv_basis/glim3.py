"""Glimmer: 32K windows, sliding-layer keys averaged over positions; writes the two arms."""
from glim import *
W=32768; inv=500000.0**(-torch.arange(64,device=dev,dtype=torch.float64)/64); rr=torch.arange(0,W,16,device=dev); col=torch.arange(W,device=dev)
def mm(l,n,h): return np.memmap(f"dump-g/{n}{l}.bf16",dtype=np.int16,mode="r").reshape(-1,h,D)
T=lambda a:torch.from_numpy(np.array(a)).view(torch.bfloat16).to(dev)
def R(s):
    r=torch.zeros(D,D,device=dev,dtype=torch.float64); i=torch.arange(64,device=dev); c,n=torch.cos(s*inv),torch.sin(s*inv); r[i,i]=c; r[i+64,i+64]=c; r[i,i+64]=-n; r[i+64,i]=n; return r
RS=[R(s) for s in torch.linspace(0,131072-W,128).tolist()]
spread=lambda M:sum(r@M@r.T for r in RS)/len(RS)
x=T(mm(0,"k",KH)[:W])[:,0].double(); a=x[:,:64]+1j*x[:,64:]; p=col[:,None]*inv[None]; z=lambda s:float((a*torch.polar(torch.ones_like(p),s*p)).mean(0).abs().mean()); print("rotation check raw",z(0),"un-rotated",z(-1),"wrong way",z(1))
t0=time.time(); G=outputs(); A={"G84":[],"GL32":[]}; n=len(mm(0,"k",KH))//W; print("windows",n,flush=True)
for l in range(L):
    st=[dict(k1=0,k2=0,v1=0,v2=0,pw=0,qq=0,gg=0) for _ in range(KH)]
    for w in range(n):
        s=slice(w*W,(w+1)*W); r=slice(w*2048,(w+1)*2048); kw,vw,qw,gw=T(mm(l,"k",KH)[s]),T(mm(l,"v",KH)[s]),T(mm(l,"q",NH)[r]),T(mm(l,"g",NH)[r]); pick=torch.randint(32,2048,(256,),device=dev)
        for h in range(KH):
            o=st[h]; kc,vc=kw[:,h].float(),vw[:,h].float(); wk=torch.zeros(W,device=dev); wv=wk.clone(); e=slice(GH*h,GH*h+GH)
            for c in pick.split(64):
                a=torch.einsum("qhd,kd->hqk",qw[c,e].float(),kc)*SC; row=rr[c][None,:,None]; bad=col[None,None]>row
                if not full[l]: bad=bad|(col[None,None]<=row-2048)
                p=a.masked_fill_(bad,-1e30).softmax(-1); wv+=p.pow(2).sum((0,1)); wk+=(p*(1-p)).pow(2).sum((0,1)); o["pw"]=o["pw"]+p.double().pow(2).sum((1,2))/256/n
            for y,ww,b in((kc,wk,"k"),(vc,wv,"v")):
                u=(ww/ww.mean()*.5+.5).double()/W/n; y=y.double(); o[b+"1"]=o[b+"1"]+(u[:,None]*y).sum(0); o[b+"2"]=o[b+"2"]+(y*u[:,None]).T@y
            q=qw[:,e].double(); x=torch.sigmoid(gw[:,e].float()).double(); o["qq"]=o["qq"]+torch.einsum("nhi,nhj->hij",q,q)/2048/n; o["gg"]=o["gg"]+torch.einsum("nhi,nhj->hij",x,x)/2048/n
    rows={k:[[],[]] for k in A}
    for h in range(KH):
        o=st[h]; Cv=o["v2"]-torch.outer(o["v1"],o["v1"]); Ms=[G[l,GH*h+j].to(dev)*o["gg"][j] for j in range(GH)]; Mv=sum(o["pw"][j]*Ms[j] for j in range(GH)); Mq=sum(float((Ms[j]*Cv).sum())*o["qq"][j] for j in range(GH)); k1,k2=o["k1"],o["k2"]
        if not full[l]: k1=sum(r@k1 for r in RS)/len(RS); k2=spread(k2); Mq=spread(Mq)
        K=half(k2-torch.outer(k1,k1),Mq,k1.float(),"int8")
        for k,v in(("G84","int4"),("GL32","lloyd4x32")): rows[k][0].append(K); rows[k][1].append(half(Cv,Mv,o["v1"].float(),v))
    for k in A: A[k].append(rows[k])
for k in A: save(f"sim-{k}.bin",A[k])
print(f"done {time.time()-t0:.0f}s")
