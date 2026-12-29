import sys, time; sys.path[:0] = ['C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
import numpy as np, torch, red_micro as RM
torch.set_num_threads(4); q = np.load('C:/tscmp/ext_cs/cuantiles_cs.npy'); x, xf, y = torch.randn(512, 32, 10), torch.randn(512, 32, 14), (torch.rand(512) > .5).float()
for n, h in [(a, b) for a, b in RM.CATALOGO.items() if "3" in a and "MR" not in a]:
    torch.manual_seed(1); r = h(q); np_ = sum(p.numel() for p in r.parameters())
    x = torch.randn(512, 32, getattr(r, 'ne1', 10))
    if hasattr(r, 'calibrar2'): r.calibrar2(x, xf)
    elif hasattr(r, 'calibrar'): r.calibrar(x[:, -1])
    for i in range(6):
        if i == 1: t = time.time()
        r.zero_grad(); o = r(x, xf, audit=True); RM.perdida(o, y, 1., 1.).backward()
    mal = [k for k, p in r.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum() == 0]; print(n, np_, 'parametros', round((time.time() - t)/5*1000), 'ms/lote 512; sin gradiente:', mal)
    # causalidad y orden: cambiar el tramo mas antiguo solo cambia a traves de la rama rapida; salida finita
    assert torch.isfinite(o['z']).all()
# diferencias finitas de la neurona rapida no aplican (escalon); se compara la rama rapida con un bucle autograd
import math, rapido as Q, tialif_2h as T2; N = 24; I = torch.randn(16, 32, N, requires_grad=True); td, ts = torch.full((N,), .14, requires_grad=True), torch.full((N,), .26, requires_grad=True); a = 2.**(-.1/torch.tensor([.1, .3, .8, 2.]).repeat_interleave(6)); g = .5*(1 - a); w = [torch.randn(16, 32, N) for _ in range(4)]
s = sum((u*v).sum() for u, v in zip(Q.tslif(I, td, ts, a, g, 1), w)); G1 = torch.autograd.grad(s, (I, td, ts)); d = v = sd = ss = torch.zeros(16, N); R = [[], [], [], []]
for t in range(32): i = I[:, t]; d = a*d + (1 - a)*i - g*td*sd; sd = T2.Escalon.apply(d - td); v = .1*v - .3*d + .9*i - .2*ts*ss; ss = T2.Escalon.apply(v - ts); [R[j].append(q_) for j, q_ in enumerate((d, v, sd, ss))]
s2 = sum((torch.stack(u, 1)*v_).sum() for u, v_ in zip(R, w)); G2 = torch.autograd.grad(s2, (I, td, ts)); print('rama rapida frente a autograd:', float(s), float(s2), [float((p - q_).abs().max()/q_.abs().max()) for p, q_ in zip(G1, G2)])
