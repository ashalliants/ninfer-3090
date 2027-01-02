"""KLD ratio on assistant rows only. role.py base arms... -- ids"""
import csv,sys,os,numpy as np
S,E,A=200022,(200007,200008),None
def rd(i,n):
    r=list(csv.DictReader(open(f"out-gsess{i}-{n}/rows.tsv"),delimiter="\t")); t=np.array([int(x["target"]) for x in r]); m=np.zeros(len(t),bool); on=False
    M=200023; asst=140680; pend=False
    for j in range(len(t)):
        if t[j]==S: on=False; pend=False; continue
        if j and t[j-1]==S: pend=t[j]==asst; continue
        if t[j]==M and pend: on=True; pend=False; continue
        m[j]=on
        if t[j] in E: on=False
    f=lambda k:np.array([float(x[k]) for x in r])
    return m,f("kld"),f("nll"),f("nll_base")
a=sys.argv[1:]; k=a.index("--"); arms,ids=a[:k],a[k+1:]; rng=np.random.default_rng(0); pool={}
for i in ids:
    for n in arms:
        if not os.path.exists(f"out-gsess{i}-{n}/rows.tsv"): continue
        m,kl,nl,nb=rd(i,n); pool.setdefault(n,{})[i]=(kl[m],nl[m]-nb[m],nb[m])
    b=pool[arms[0]][i]; print(f"gsess{i} assistant rows {len(b[0])} reference PPL {np.exp(b[2].mean()):.2f} | "+"  ".join(f"{n} {pool[n][i][0].mean():.5f}"+(f" ({pool[n][i][0].mean()/b[0].mean():.2f})" if n!=arms[0] else "") for n in arms if i in pool.get(n,{})))
ok=[i for i in ids if all(i in pool.get(n,{}) for n in arms)]
blk=lambda x:x[:len(x)//64*64].reshape(-1,64).mean(1)
if ok:
    B=np.concatenate([blk(pool[arms[0]][i][0]) for i in ok]); I=rng.integers(0,len(B),(4000,len(B)))
    for n in arms:
        K=np.concatenate([blk(pool[n][i][0]) for i in ok]); d=np.concatenate([pool[n][i][1] for i in ok]); r=K[I].mean(1)/B[I].mean(1)
        print(f"ALL {n}: kld {K.mean():.5f} ratio {K.mean()/B.mean():.2f} [{np.quantile(r,.025):.2f}-{np.quantile(r,.975):.2f}] ppl {100*(np.exp(d.mean())-1):+.2f}%")
