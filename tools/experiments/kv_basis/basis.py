"""The half-whitened codec as four matrices around the real rk4v4 cache, whose kernels rotate K and Q by H themselves (V not)."""
from half import *
S=torch.load("stats2.pt"); H=hadamard()
with open("h4.basis","wb") as f:
    f.write(struct.pack("<2i",L,KH)); w=lambda m,c:f.write(m.float().cpu().numpy().tobytes()+c.float().cpu().numpy().tobytes()); z=torch.zeros(D,device=dev)
    for l in S:
        K=[half(s["k"][1],s["Mq"],s["k"][0],"lloyd4")[0] for s in l]; V=[half(s["v"][1],s["Mv"],s["v"][0],"int4")[0] for s in l]
        # Any split of scale between q and k cancels; centre both near unit size.
        for h in K: w((h.dec@H).T,z)
        for h in K: e=H@h.enc; w(e,-e@h.mean)
        for h in V: w(h.enc,-h.enc@h.mean)
        for h in V: w(h.dec,h.mean)
    print("K enc max",float(K[0].enc.abs().max()),"dec max",float(K[0].dec.abs().max()))
