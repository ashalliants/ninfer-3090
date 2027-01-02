"""Streaming statistics from 32K windows, per source. q and g are saved every 16th token."""
from kvx import *
import glob,time
W=32768; G=torch.load("wo.pt").to(dev)
def mm(d,l,n,h): return np.memmap(f"{d}/{n}{l}.bf16",dtype=np.int16,mode="r").reshape(-1,h,D)
def T(a): return torch.from_numpy(np.array(a)).view(torch.bfloat16).to(dev)
def run(src):
    d="dump-"+src; out=[]; t0=time.time(); n=len(mm(d,0,"k",KH))//W; rr=torch.arange(0,W,16,device=dev)
    for l in range(L):
        K,V,Q,g=(mm(d,l,a,h) for a,h in(("k",KH),("v",KH),("q",24),("g",24))); row=[dict(k=[0,0],v=[0,0],pw=0,qq=0,gg=0) for _ in range(KH)]
        for w in range(n):
            s=slice(w*W,(w+1)*W); r=slice(w*2048,(w+1)*2048); kw,vw,qw,gw=T(K[s]),T(V[s]),T(Q[r]),T(g[r])
            pick=torch.randint(32,2048,(512,),device=dev).sort()[0]
            for h in range(KH):
                kc,vc=kw[:,h].float(),vw[:,h].float(); wk=torch.zeros(W,device=dev); wv=wk.clone(); pw=torch.zeros(6,device=dev,dtype=torch.float64)
                for c in pick.split(128):
                    a=torch.einsum("qhd,kd->hqk",qw[c,6*h:6*h+6].float(),kc)/16; a.masked_fill_(torch.arange(W,device=dev)[None,None]>rr[c][None,:,None],-1e30); p=a.softmax(-1)
                    wv+=p.pow(2).sum((0,1)); wk+=(p*(1-p)).pow(2).sum((0,1)); pw+=p.double().pow(2).sum((1,2))
                o=row[h]
                for key,x,ww in(("k",kc,wk),("v",vc,wv)):
                    u=ww/ww.mean()*.5+.5; u=u.double()/W; x=x.double(); o[key][0]=o[key][0]+(u[:,None]*x).sum(0); o[key][1]=o[key][1]+(x*u[:,None]).T@x
                o["pw"]=o["pw"]+pw/512
                q=qw[:,6*h:6*h+6].double(); x=torch.sigmoid(gw[:,6*h:6*h+6].float()).double()
                o["qq"]=o["qq"]+torch.einsum("nhi,nhj->hij",q,q)/2048; o["gg"]=o["gg"]+torch.einsum("nhi,nhj->hij",x,x)/2048
        out.append([{k:([y.cpu() for y in v] if isinstance(v,list) else v.cpu()) for k,v in o.items()} for o in row]); print(src,l,n,f"{time.time()-t0:.0f}s",flush=True)
    torch.save((n,out),f"st-{src}.pt")
if __name__=="__main__": run(sys.argv[1])
