"""Experiment: query-weighted transform coding of the 27B's KV cache. See README in this folder."""
import numpy as np, torch, struct, sys, os
L, KH, D, WIN = 16, 4, 256, 4095
dev = "cuda"
LV = {1:[.79788], 2:[.4528,1.5104], 3:[.2451,.7560,1.3439,2.1520],
      4:[.1284,.3881,.6568,.9424,1.2562,1.6181,2.0690,2.7326]}

def lloyd(bits):
    """Lloyd-Max for N(0,1), by iteration on a fine grid."""
    if bits in LV: return LV[bits]
    x = torch.linspace(0, 7, 400001, dtype=torch.float64); p = torch.exp(-x*x/2)
    n = 1 << (bits-1); l = torch.linspace(.02, 3.8, n, dtype=torch.float64)
    for _ in range(3000):
        i = torch.bucketize(x, (l[1:]+l[:-1])/2)
        l = torch.zeros(n, dtype=torch.float64).index_add_(0, i, p*x)/torch.zeros(n, dtype=torch.float64).index_add_(0, i, p)
    return l.tolist()
for b in (5, 6): LV[b] = lloyd(b)
def mse(bits):
    x = torch.linspace(0, 7, 100001, dtype=torch.float64); p = torch.exp(-x*x/2); l = torch.tensor(LV[bits], dtype=torch.float64)
    return float((p*(x-l[torch.bucketize(x, (l[1:]+l[:-1])/2)])**2).sum()/p.sum())
F = [1.0] + [mse(b) for b in range(1, 7)]

def hadamard():
    h = torch.ones(1, 1, device=dev)
    while h.shape[0] < D: h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h/16

def load(d, layer, name, heads):
    a = np.fromfile(f"{d}/{name}{layer}.bf16", dtype=np.uint16)
    t = torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16)
    return t.view(-1, heads, D)

class Head:
    """One head's codec: z = enc (x - mean), per-dimension bits, per-group scale."""
    def __init__(s, mean, enc, dec, bits, group, sigma, mode):
        s.mean, s.enc, s.dec = mean.float(), enc.float(), dec.float()
        s.bits, s.group, s.sigma, s.mode = bits, group, sigma.float(), mode
    def bytes(s): return float(s.bits.sum())/8 + 2*len(s.mode)
    def __call__(s, x):
        z = (x.float()-s.mean) @ s.enc.T / s.sigma; out = torch.zeros_like(z)
        for g, m in enumerate(s.mode):
            sel = ((s.group == g) & (s.bits > 0)).nonzero()[:, 0]
            if not len(sel): continue
            y = z[:, sel]; b = s.bits[sel]
            if m == 1:
                top = (1 << (int(b[0])-1))-1; sc = (y.abs().amax(1, True)/top).half().float().clamp_min(1e-9)
                out[:, sel] = sc*(y/sc).round().clamp(-top, top); continue
            r = y.pow(2).mean(1, True).sqrt().clamp_min(1e-9); c = torch.zeros_like(y)
            for bb in b.unique().tolist():
                j = b == bb; l = torch.tensor(LV[bb], device=dev); u = y[:, j]/r
                c[:, j] = l[torch.bucketize(u.abs(), (l[1:]+l[:-1])/2, right=True)]*torch.where(u < 0, -1., 1.)
            w = s.sigma[sel]**2
            out[:, sel] = c*((w*y*c).sum(1, True)/(w*c*c).sum(1, True)).half().float()
        return (out*s.sigma) @ s.dec.T + s.mean

def rk_key():
    H = hadamard(); g = torch.arange(D, device=dev)//64
    return Head(torch.zeros(D, device=dev), H, H, torch.full((D,), 4, device=dev), g, torch.ones(D, device=dev), [0]*4)
def rk_val(mean):
    H = hadamard(); g = torch.arange(D, device=dev)//32
    return Head(mean, H, H, torch.full((D,), 4, device=dev), g, torch.ones(D, device=dev), [1]*8)

def allocate(var, budget_bits, allowed):
    """Lowest sum var*F[b] with sum b <= budget: the convex hull walked greedily."""
    bits = torch.zeros(D, dtype=torch.long); v = var.double().cpu(); left = budget_bits
    import heapq
    def step(d):
        b = int(bits[d]); best = None
        for n in allowed:
            if n > b:
                gain = float(v[d])*(F[b]-F[n])/(n-b)
                if best is None or gain > best[0]: best = (gain, n)
        return best
    h = [(-step(d)[0], d) for d in range(D)]; heapq.heapify(h)
    while h:
        _, d = heapq.heappop(h); s = step(d)
        if s is None or s[1]-int(bits[d]) > left: continue
        left -= s[1]-int(bits[d]); bits[d] = s[1]; n = step(d)
        if n: heapq.heappush(h, (-n[0], d))
    return bits.to(dev)

def transform(cov, metric, mean, budget_bytes, groups=4, allowed=(1,2,3,4,5,6), ridge=1e-2, order="seq", mix=True, bits=None):
    """KLT of the metric-weighted vector. `mix` spreads equal-bit dimensions with a random rotation."""
    M = metric.double(); M = M + ridge*M.diagonal().mean()*torch.eye(D, device=dev, dtype=torch.float64)
    e, U = torch.linalg.eigh(M); S = (U*e.sqrt()) @ U.T; Si = (U/e.sqrt()) @ U.T
    lam, V = torch.linalg.eigh(S @ cov.double() @ S); lam = lam.flip(0).clamp_min(1e-30); V = V.flip(1)
    if bits is None: bits = allocate(lam, int(budget_bytes*8)-16*groups, allowed)
    enc, dec = V.T @ S, Si @ V; sig = lam.sqrt()
    idx = torch.arange(D, device=dev); live = bits > 0
    rank = torch.cumsum(live, 0)-1
    group = (rank % groups if order == "mix" else rank*groups//max(1, int(live.sum()))).clamp_min(0)
    if mix:  # within runs of equal bits, equalise the variances so outliers spread (Gaussian-ise)
        gen = torch.Generator(device=dev).manual_seed(0)
        for b in bits.unique().tolist():
            if b == 0: continue
            j = (bits == b).nonzero()[:, 0]
            for run in j.split(64):
                n = len(run)
                if n < 4: continue
                # Work on unit-variance coordinates: a rotation keeps them unit variance but
                # would mix distortions, so rotate the raw ones and average the variance.
                Q, _ = torch.linalg.qr(torch.randn(n, n, device=dev, dtype=torch.float64, generator=gen))
                enc[run] = Q @ enc[run]; dec[:, run] = dec[:, run] @ Q.T
                sig[run] = (((Q*Q) @ lam[run])).sqrt()
    H = Head(mean, enc, dec, bits, group, sig, [0]*groups); H.lam = lam; H.D = float((lam*torch.tensor([F[int(b)] for b in bits], device=dev, dtype=torch.float64)).sum()); return H

def attend(q, k, v, rows):
    """Causal attention output of query rows `rows` (one window, one KV head, its query heads)."""
    s = torch.einsum("qhd,kd->hqk", q[rows].float(), k)/16
    s.masked_fill_(torch.arange(k.shape[0], device=dev)[None, None] > rows[None, :, None], -1e30)
    p = s.softmax(-1); return p, torch.einsum("hqk,kd->hqd", p, v)

def save(path, codec):
    """codec[layer][0 key, 1 value][head] -> the file NINFER_KV_SIM reads."""
    lv = np.zeros((7, 32), np.float32)
    for b in range(1, 7): lv[b, :len(LV[b])] = LV[b]
    with open(path, "wb") as f:
        f.write(struct.pack("<2i", L, KH)); f.write(lv.tobytes())
        for layer in codec:
            for side in layer:
                for h in side:
                    if h is None: f.write(bytes(4*(2+32+256*4)+8*D*D)); continue
                    mode = (h.mode+[0]*32)[:32]
                    f.write(struct.pack("<2i32i", 1, len(h.mode), *mode))
                    for t, ty in ((h.bits, np.int32), (h.group, np.int32), (h.sigma, np.float32), (h.mean, np.float32), (h.enc, np.float32), (h.dec, np.float32)):
                        f.write(t.detach().cpu().numpy().astype(ty).tobytes())
