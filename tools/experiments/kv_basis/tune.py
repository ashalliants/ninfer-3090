from half import *
import time
S=torch.load("stats2.pt"); G=torch.load("wo.pt").to(dev); H=hadamard().double()
def covw(x,w):
    x=x.double(); w=w.double()/w.double().sum(); m=(w[:,None]*x).sum(0); y=x-m; return (y*w[:,None]).T@y,m.float()
def prep(L_,h,nw=3,rows_n=128,seed=1):
    """Held-back windows and the output metric per query head, whitened so a plain square error is the residual's."""
    k=load("dump-dev",L_,"k",KH); v=load("dump-dev",L_,"v",KH); q=load("dump-dev",L_,"q",24); g=load("dump-dev",L_,"g",24); torch.manual_seed(seed); w=[]
    R=[]
    for j in range(6):
        x=torch.sigmoid(g[:,6*h+j].to(dev).float()).double(); M=G[L_,6*h+j]*(x.T@x/len(x)); e,U=torch.linalg.eigh(M); R.append(((U*e.clamp_min(0).sqrt())@U.T).float())
    R=torch.stack(R)
    for i in range(nw):
        s=slice(i*2*WIN,(i*2+1)*WIN) if i*2<5 else None; rows=torch.randint(256,WIN,(rows_n,),device=dev)
        kw,vw,qw=k[s,h].to(dev).float(),v[s,h].to(dev).float(),q[s,6*h:6*h+6].to(dev); w.append((kw,vw,qw,rows,attend(qw,kw,vw,rows)[1]))
    return R,w
def score(R,w,ck,cv):
    t=0.
    for kw,vw,qw,rows,a in w:
        b=attend(qw,ck(kw) if ck else kw,cv(vw) if cv else vw,rows)[1]; t+=float(torch.einsum("hqd,hde->hqe",b-a,R).double().pow(2).sum())
    return t
if __name__=="__main__":
    t0=time.time(); tot={}
    for L_,h in ((1,0),(3,2),(6,1),(8,3),(10,0),(12,2),(14,1),(15,3)):
        s=S[L_][h]; R,w=prep(L_,h); K=load("dump-cal",L_,"k",KH)[:,h].to(dev).float(); V=load("dump-cal",L_,"v",KH)[:,h].to(dev).float(); Q=load("dump-cal",L_,"q",24)[:,6*h:6*h+6]
        wv=torch.zeros(len(K),device=dev); wk=wv.clone()
        for i in range(0,len(K)//WIN):
            z=slice(i*WIN,(i+1)*WIN); rows=torch.randint(64,WIN,(160,),device=dev); p,_=attend(Q[z].to(dev),K[z],V[z],rows); wv[z]=p.pow(2).sum((0,1)); wk[z]=(p*(1-p)).pow(2).sum((0,1))
        arms={"rk K":(rk_key(),None),"rk V":(None,rk_val(s["mv"]))}
        for f in (0,.25,.5,.75,.95):
            fl=lambda w_:w_/w_.mean()*f+1-f
            Ck,mk=covw(K,fl(wk)); Cv,mv=covw(V,fl(wv)); 
            for r in (1e-4,1e-3,1e-2):
                if f!=.5 and r!=1e-3: continue
                arms[f"K att{f} ridge{r}"]=(half(Ck,s["Mq"],mk,"lloyd4",r)[0],None); arms[f"V att{f} ridge{r}"]=(None,half(Cv,s["Mv"],mv,"int4",r)[0])
            if f==.5:
                for p in (.15,.2,.3): arms[f"K pow{p}"]=(half(Ck,s["Mq"],mk,"lloyd4",1e-3,p)[0],None); arms[f"V pow{p}"]=(None,half(Cv,s["Mv"],mv,"int4",1e-3,p)[0])
                arms["K mq-plain"]=(half(Ck,s["q"],mk,"lloyd4")[0],None); arms["V plain metric"]=(None,half(Cv,torch.eye(D,device=dev,dtype=torch.float64),mv,"int4")[0])
        r={n:score(R,w,*c) for n,c in arms.items()}
        for n,x in r.items(): tot.setdefault(n,[]).append(x/r["rk "+n[0] if n[:2]!="rk" else n])
        print(L_,h,f"{time.time()-t0:.0f}s",flush=True)
    for n,x in sorted(tot.items()): print(f"{n:22} {np.exp(np.mean(np.log(x))):.3f}  {np.round(x,2).tolist()}")
