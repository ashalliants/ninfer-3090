"""GPU-friendly layouts: sorted transform dimensions cut into blocks of one bit width, one FP16 scale per block."""
from kvx import *
import itertools
FB={0:1.0,2:F[2],3:F[3],4:F[4],5:F[5],6:F[6],8:3.2e-5}
def block_transform(cov, metric, mean, layout, ridge=1e-2):
    """layout: [(bits, dims), ...] in falling variance order, dims sum to 256 (bits 0 = dropped)."""
    M=metric.double(); M=M+ridge*M.diagonal().mean()*torch.eye(D,device=dev,dtype=torch.float64)
    e,U=torch.linalg.eigh(M); S=(U*e.sqrt())@U.T; Si=(U/e.sqrt())@U.T
    lam,V=torch.linalg.eigh(S@cov.double()@S); lam=lam.flip(0).clamp_min(1e-30); V=V.flip(1)
    enc,dec=V.T@S,Si@V; bits=torch.zeros(D,dtype=torch.long,device=dev); group=bits.clone(); sig=torch.ones(D,device=dev); mode=[]; i=0
    gen=torch.Generator(device=dev).manual_seed(0)
    for b,n in layout:
        r=torch.arange(i,i+n,device=dev); i+=n; bits[r]=b
        if b==0: continue
        group[r]=len(mode); mode.append(1 if b==8 else 0)
        Q,_=torch.linalg.qr(torch.randn(n,n,device=dev,dtype=torch.float64,generator=gen)); enc[r]=Q@enc[r]; dec[:,r]=dec[:,r]@Q.T
    assert i==D; return Head(mean,enc,dec,bits,group,sig,mode),lam
def spectra(S):
    out={}
    for l in range(L):
        for h in range(KH):
            s=S[l][h]
            for side,(c,m) in enumerate(((s["k"][1],s["Mq"]),(s["v"][1],s["Mv"]))):
                M=m.double(); M=M+1e-2*M.diagonal().mean()*torch.eye(D,device=dev,dtype=torch.float64); e,U=torch.linalg.eigh(M); R=(U*e.sqrt())@U.T
                out[l,side,h]=torch.linalg.eigvalsh(R@c.double()@R).flip(0).clamp_min(0).cpu().numpy()
    return out
def search(lam,widths,size,budget,nblk):
    """Best falling-width layout under `budget` bytes: one template for the given spectra (sum of block arithmetic means x F)."""
    tot=np.sum(lam,0); N=D//size; blk=tot.reshape(N,size).sum(1); ws=sorted(widths,reverse=True); best=(1e99,None)
    def rec(k,i,cost,bytes_,lay):
        nonlocal best
        if cost>=best[0] or bytes_>budget: return
        if k==len(ws):
            if i==N: best=(cost,lay)
            return
        for n in range(N-i+1):
            rec(k+1,i+n,cost+blk[i:i+n].sum()*FB[ws[k]],bytes_+n*(size*ws[k]/8+(2 if ws[k] else 0)),lay+[(ws[k],size)]*n)
    rec(0,0,0.,0.,[]); return best
def short(l): 
    o=[]; 
    for b,g in itertools.groupby(l,key=lambda x:x[0]): o.append(f"{b}x{sum(x[1] for x in g)}")
    return " ".join(o)
