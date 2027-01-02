"""Transforms from long-window statistics, optionally averaged over every position up to SPAN."""
from half import *
SPAN=131072; W=32768
inv=10000000.0**(-torch.arange(32,device=dev,dtype=torch.float64)/32)
def rot(s):
    R=torch.eye(D,device=dev,dtype=torch.float64); i=torch.arange(32,device=dev); c,n=torch.cos(s*inv),torch.sin(s*inv)
    R[i,i]=c; R[i+32,i+32]=c; R[i,i+32]=-n; R[i+32,i]=n; return R
def spread(M2,m=None,n=256):
    o=torch.zeros_like(M2); mo=None if m is None else torch.zeros_like(m)
    for s in torch.linspace(0,SPAN-W,n).tolist():
        R=rot(s); o+=R@M2@R.T/n
        if m is not None: mo+=R@m/n
    return o,mo
def check():
    x=torch.from_numpy(np.array(np.memmap("dump-agent/k5.bf16",dtype=np.int16,mode="r")[:W*KH*D])).view(torch.bfloat16).view(W,KH,D)[:,0].to(dev).double()
    a=x[:,:32]+1j*x[:,32:64]; p=torch.arange(W,device=dev)[:,None]*inv[None]
    print("rotation check: mean size raw",float(a.mean(0).abs().mean()),"un-rotated",float((a*torch.polar(torch.ones_like(p),-p)).mean(0).abs().mean()),"wrong way",float((a*torch.polar(torch.ones_like(p),p)).mean(0).abs().mean()))
def build(srcs,shift,kk="lloyd4",vk="int4"):
    st=[torch.load(f"st-{s}.pt") for s in srcs]; n=sum(x[0] for x in st); G=torch.load("wo.pt").to(dev); out=[]
    for l in range(L):
        row=[[],[]]
        for h in range(KH):
            c=lambda f:sum(f(x[1][l][h]).to(dev).double() for x in st)/n
            km,k2=c(lambda o:o["k"][0]),c(lambda o:o["k"][1]); vm,v2=c(lambda o:o["v"][0]),c(lambda o:o["v"][1]); pw,qq,gg=c(lambda o:o["pw"]),c(lambda o:o["qq"]),c(lambda o:o["gg"])
            Cv=v2-torch.outer(vm,vm); Ms=[G[l,6*h+j].double()*gg[j] for j in range(6)]; Mv=sum(pw[j]*Ms[j] for j in range(6)); Mq=sum(float((Ms[j]*Cv).sum())*qq[j] for j in range(6))
            if shift: k2,km=spread(k2,km); Mq,_=spread(Mq)
            row[0].append(half(k2-torch.outer(km,km),Mq,km.float(),kk)[0]); row[1].append(half(Cv,Mv,vm.float(),vk)[0])
        out.append(row)
    return out
def write(name,c):
    H=hadamard(); w=lambda f,m,c_:f.write(m.float().cpu().numpy().tobytes()+c_.float().cpu().numpy().tobytes()); z=torch.zeros(D,device=dev)
    with open(name+".basis","wb") as f:
        f.write(struct.pack("<2i",L,KH))
        for K,V in c:
            for h in K: w(f,(h.dec@H).T,z)
            for h in K: e=H@h.enc; w(f,e,-e@h.mean)
            for h in V: w(f,h.enc,-h.enc@h.mean)
            for h in V: w(f,h.dec,h.mean)
if __name__=="__main__":
    check(); write("N1",build(["pub"],False)); write("N2",build(["pub"],True)); write("N3",build(["pub","agent"],True)); print("written")
