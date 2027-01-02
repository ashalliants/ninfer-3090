import csv,glob,os,numpy as np
rng=np.random.default_rng(0)
def rd(n):
    r=list(csv.DictReader(open(f"{n}/rows.tsv"),delimiter="\t")); return np.array([float(x["kld"]) for x in r]),np.array([float(x["nll"])-float(x["nll_base"]) for x in r])
def blk(x): return x[:len(x)//128*128].reshape(-1,128).mean(1)
def rep(base,names,pre):
    if not os.path.exists(f"{pre}{base}/rows.tsv"): print("missing",pre+base); return
    b,bn=rd(pre+base); B=blk(b); I=rng.integers(0,len(B),(4000,len(B)))
    print(f"{pre}{base}: kld {b.mean():.5f} ppl {100*(np.exp(bn.mean())-1):+.2f}% rows {len(b)}")
    for n in names:
        if not os.path.exists(f"{pre}{n}/rows.tsv"): print("missing",n); continue
        k,d=rd(pre+n); K=blk(k); r=K[I].mean(1)/B[I].mean(1); print(f"  {n}: kld {k.mean():.5f} ratio {k.mean()/b.mean():.2f} [{np.quantile(r,.025):.2f}-{np.quantile(r,.975):.2f}] ppl {100*(np.exp(d.mean())-1):+.2f}%")
rep("rk4real",["basis4","h4","A280"],"out-ref-"); rep("int8",["B368","C368","h8"],"out-ref-"); rep("rk8v4",["h84"],"out-ref-"); rep("real",["h84","L32"],"out-gref-")
