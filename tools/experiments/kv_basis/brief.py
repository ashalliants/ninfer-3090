import sys,csv
h=None
for line in sys.stdin:
    line=line.strip()
    if line.startswith("=="): print(line)
    elif line.startswith("label,"): h=next(csv.reader([line]))
    elif h and line[:2] in("pp","tg"):
        r=dict(zip(h,next(csv.reader([line.replace('\\','/')])))); print("  ",r["label"],{k:v[:9] for k,v in r.items() if ("tps" in k or "tok_s" in k or "per_s" in k or "accept" in k or "spec_rounds"==k) and v})
