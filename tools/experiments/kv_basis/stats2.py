"""Second statistics pass: per-query-head output metrics (projection x gate) and importance-weighted query moments."""
from kvx import *
S=torch.load("stats.pt"); G=torch.load("wo.pt").to(dev); torch.manual_seed(0)
for L_ in range(L):
    g=load("dump-dev",L_,"g",24); K=load("dump-cal",L_,"k",KH); V=load("dump-cal",L_,"v",KH); Q=load("dump-cal",L_,"q",24)
    for h in range(KH):
        kc=K[:,h].to(dev).float(); vc=V[:,h].to(dev).float(); Mv=torch.zeros(D,D,device=dev,dtype=torch.float64); Mq=Mv.clone(); pw=torch.zeros(6,device=dev,dtype=torch.float64); om=[]
        for w in range(0,len(kc)//WIN,4):
            s=slice(w*WIN,(w+1)*WIN); rows=torch.randint(128,WIN,(128,),device=dev); p,a=attend(Q[s,6*h:6*h+6].to(dev),kc[s],vc[s],rows)
            pw+=p.double().pow(2).sum(-1).mean(-1)
        for j in range(6):
            x=torch.sigmoid(g[:,6*h+j].to(dev).float()).double(); M=G[L_,6*h+j]*(x.T@x/len(x)); Mv+=pw[j]*M
            omega=float((M*S[L_][h]["v"][1]).sum()); om.append(omega); q=Q[::6,6*h+j].to(dev).double(); Mq+=omega*(q.T@q)/len(q)
        S[L_][h]["Mv"]=Mv/len(range(0,len(kc)//WIN,4)); S[L_][h]["Mq"]=Mq
    print(L_,[round(x,3) for x in om],flush=True)
torch.save(S,"stats2.pt")
