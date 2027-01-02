# comb.py out  keyfile:side  valuefile:side   -> keys from one codec, values from another ("-" = leave exact)
import sys
H=8+4*7*32; import numpy as np
S=4*(2+32+256*4)+8*256*256
def main(out,k,v,L,KH):
    src={f:open(f"sim-{f}.bin","rb").read() for f in {k,v}-{"-"}}; any_=next(iter(src.values())); o=bytearray(any_[:H])
    for l in range(L):
        for s,f in ((0,k),(1,v)):
            a=H+(2*l+s)*KH*S; o+= src[f][a:a+KH*S] if f!="-" else bytes(KH*S)
    open(f"sim-{out}.bin","wb").write(o)
main(sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
