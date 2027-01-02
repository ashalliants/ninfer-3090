from blocks import *
import json
S=torch.load("stats2.pt"); sp=spectra(S); P=torch.load("probe.pt")
Kp=[.89,1.32,1.75,1.66,1.42,1.71,2.25,2.21,1.47,1.01,1.29,.94,1.04,.62,.82,.87]; Vp=[.84,.99,1.07,1.37,1.31,1.13,1.29,1.16,1.12,.73,.85,.65,.84,.49,.53,.79]
W={(l,s):(Kp,Vp)[s][l]*1e-3/P[l,s] for l in range(L) for s in (0,1)}
lam={a:v*W[a[0],a[1]] for a,v in sp.items()}; torch.save((sp,W),"spectra.pt")
base=None
for total in (280,330,370,400):
    for ws,size in (((8,4,2,0),32),((8,4,0),32),((8,4,3,2,0),32),((8,6,4,3,2,0),32),((8,6,4,2,0),32),((6,4,2,0),32),((8,6,4,2,0),64),((8,5,4,3,2,0),32),((4,),64)):
        r=None
        for bk in range(total//2-24,total//2+25,4):
            a=search([lam[l,0,h] for l in range(L) for h in range(KH)],ws,size,bk,0); b=search([lam[l,1,h] for l in range(L) for h in range(KH)],ws,size,total-bk,0)
            if a[1] and b[1] and (r is None or a[0]+b[0]<r[0]): r=(a[0]+b[0],short(a[1]),short(b[1]))
        if r: print(total,ws,size,f"pred {r[0]*1e3:.2f}  K[{r[1]}] V[{r[2]}]",flush=True)
