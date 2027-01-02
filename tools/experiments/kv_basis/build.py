"""Learn the per-head statistics once, then write codec files for a list of budgets."""
from kvx import *
import time
def cov(x,w):
    x=x.double(); w=w.double()/w.double().sum(); m=(w[:,None]*x).sum(0); y=x-m; return m.float(),(y*w[:,None]).T@y
def stats():
    torch.manual_seed(0); out=[]
    for L_ in range(L):
        K=load("dump-cal",L_,"k",KH); V=load("dump-cal",L_,"v",KH); Q=load("dump-cal",L_,"q",24); row=[]
        for h in range(KH):
            kc=K[:,h].to(dev).float(); vc=V[:,h].to(dev).float(); qc=Q[::6,6*h:6*h+6].to(dev).double().reshape(-1,D)
            wv=torch.zeros(len(kc),device=dev); wk=wv.clone()
            for w in range(len(kc)//WIN):
                s=slice(w*WIN,(w+1)*WIN); rows=torch.randint(128,WIN,(192,),device=dev)
                p,_=attend(Q[s,6*h:6*h+6].to(dev),kc[s],vc[s],rows); wv[s]=p.pow(2).sum((0,1)); wk[s]=(p*(1-p)).pow(2).sum((0,1))
            fl=lambda w:w/w.mean()*.5+.5
            row.append(dict(k=cov(kc,fl(wk)),v=cov(vc,fl(wv)),q=qc.T@qc/len(qc),mv=vc.mean(0)))
        out.append(row)
    torch.save(out,"stats.pt"); return out
if __name__=="__main__": stats()
