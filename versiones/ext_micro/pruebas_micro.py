"""El bucle rapido da las mismas salidas y gradientes que autograd (red_cs original), y velocidad."""

import sys, time, copy; sys.path[:0] = ["C:/tscmp/ext_micro", "C:/tscmp/ext_cs"]
import numpy as np, torch, red_cs as RC, red_micro as RM
torch.set_num_threads(4);  q = np.load('C:/tscmp/ext_cs/cuantiles_cs.npy')
for modo in ('dinamico', 'retardo', 'uniforme'):
    torch.manual_seed(3); a = RC.RedCS(q, modo); torch.manual_seed(3); b = RM.CSr(q, modo); assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values())); x = torch.randn(128, 32, 10); a.calibrar(x[:, -1]); b.load_state_dict(a.state_dict()); y = (torch.rand(128) > .5).float()
    la, lb = RC.perdida_cs(a, x, y), RC.perdida_cs(b, x, y); la.backward(); lb.backward(); g = max(float((p.grad - r.grad).abs().max()/(p.grad.abs().max() + 1e-12)) for p, r in zip(a.parameters(), b.parameters()))
    print(modo, 'perdida', float(la), float(lb), 'dif salida', float((a(x) - b(x)).abs().max()), 'dif gradiente relativa', g); assert abs(float(la) - float(lb)) < 1e-5 and g < 1e-3
for n, r in (('original', a), ('rapida', b)):
    t = time.time()
    for _ in range(12): r.zero_grad(); RC.perdida_cs(r, x, y).backward()
    print(n, round((time.time() - t)/12*1000, 1), 'ms por lote de 128')
x = torch.randn(512, 32, 10); y = (torch.rand(512) > .5).float(); t = time.time()
for _ in range(12): b.zero_grad(); RC.perdida_cs(b, x, y).backward()
print('rapida lote 512', round((time.time() - t)/12*1000, 1), 'ms')
