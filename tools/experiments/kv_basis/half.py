"""Half-whitening in front of an unchanged format. Key mean removal is free: q.mu is the same for every key of a row."""
from kvx import *
def half(cov, metric, mean, kind, ridge=1e-3, power=.25, floor=1e-6):
    """kind: lloyd4 (G64, rk4v4 keys), int4 (G32, values), int8 (G64)."""
    I=torch.eye(D,device=dev,dtype=torch.float64); M=metric.double(); M=M+ridge*M.diagonal().mean()*I; C=cov.double(); C=C+ridge*C.diagonal().mean()*I
    e,U=torch.linalg.eigh(M); S=(U*e.sqrt())@U.T; Si=(U/e.sqrt())@U.T; lam,V=torch.linalg.eigh(S@C@S); lam=lam.clamp_min(lam.max()*floor)
    w=lam**-power; H=hadamard().double(); enc=H@(w[:,None]*(V.T@S)); dec=(Si@V/w[None])@H.T
    g=torch.arange(D,device=dev); one=torch.ones(D,device=dev)
    if kind=="lloyd4": return Head(mean,enc,dec,torch.full((D,),4,device=dev),g//64,one,[0]*4),lam
    if kind=="lloyd32": return Head(mean,enc,dec,torch.full((D,),4,device=dev),g//32,one,[0]*8),lam
    b,n=(4,32) if kind=="int4" else (8,64)
    return Head(mean,enc,dec,torch.full((D,),b,device=dev),g//n,one,[1]*(D//n)),lam
if __name__=="__main__":
    S=torch.load("stats2.pt")
    for side,(a,m) in enumerate((("k","Mq"),("v","Mv"))):
        r=[]
        for l in range(L):
            x=y=0
            for h in range(KH):
                s=S[l][h]; _,lam=half(s[a][1],s[m],s[a][0],"int4"); x+=float(lam.sqrt().sum()**2)/D; y+=float(s[m].diagonal().sum()*(s[a][1].diagonal().sum()+(s[a][0].double()**2).sum()*(side==0)))/D
            r.append(round(x/y,3))
        print("KV"[side],"error relative to the plain rotated format, by layer",r,"mean",round(float(np.mean(r)),3))
    for name,kk,vk in (("h4","lloyd4","int4"),("h4L64","lloyd4","lloyd4"),("h4L32","lloyd4","lloyd32"),("h84L","int8","lloyd4")):
        c=[[[half(s["k"][1],s["Mq"],s["k"][0],kk)[0] for s in l],[half(s["v"][1],s["Mv"],s["v"][0],vk)[0] for s in l]] for l in S]; save(f"sim-{name}.bin",c); print(name,sum(h.bytes() for l in c for x in l for h in x))
