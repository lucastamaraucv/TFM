"""Diagnostico de la red TS-LIF oficial portada: (1) gradientes por capa; (2) dependencia de la salida respecto de la entrada; (3) aprendizaje de una tarea trivial."""
import sys, time
sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor'); sys.path.insert(0, 'C:/tscmp/src')
import numpy as np
import torch
import torch.nn.functional as F
import tslif_baseline as B

torch.set_num_threads(14)
torch.manual_seed(0)
log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)

# datos sinteticos con la MISMA escala que las variables estandarizadas; la etiqueta depende del 5.o rasgo (obi) de la ultima posicion
def lote(n, T=32, C=10, g=None):
    x = torch.randn(n, T, C, generator=g)
    y = (x[:, :, 4] > 0).float()               # etiqueta por posicion: signo del rasgo 'obi' en esa posicion
    return x, y

g = torch.Generator().manual_seed(1)
red = B.RedTSLIFOficial(C=10, T=32)
red.train()
x, y = lote(128, g=g)
lg = red.todo(x)[0]
loss = F.binary_cross_entropy_with_logits(lg, y)
loss.backward()
log('(1) NORMA DEL GRADIENTE POR CAPA (tarea trivial, un lote):')
for n, p in red.named_parameters():
    if p.grad is not None and (n.endswith('weight_g') or n.endswith('weight_v') or 'head' in n or 'decay_factor' in n or 'alpha_s' in n):
        log(f'   {n:<36} |g| = {float(p.grad.norm()):.3e}   |w| = {float(p.norm()):.3e}')

log('(2) VARIABILIDAD DE LA SALIDA ENTRE VENTANAS (logit de la ultima posicion):')
for modo in ('train', 'eval'):
    getattr(red, modo)()
    with torch.inference_mode():
        z = red(torch.randn(512, 32, 10, generator=g))
    log(f'   modo {modo:<5}: std del logit entre ventanas = {float(z.std()):.3e}')

log('(3) APRENDIZAJE DE UNA TAREA TRIVIAL (150 pasos, lote 64):')
red = B.RedTSLIFOficial(C=10, T=32)
opt = torch.optim.AdamW(red.parameters(), lr=1e-3, weight_decay=1e-2)
red.train(); t0 = time.time()
for paso in range(150):
    x, y = lote(64, g=g)
    opt.zero_grad(); lo = F.binary_cross_entropy_with_logits(red.todo(x)[0], y); lo.backward(); opt.step()
    if paso % 30 == 0 or paso == 149: log(f'   paso {paso:3d}  loss {float(lo):.4f}  ({time.time()-t0:.0f}s)')
red.eval()
with torch.inference_mode():
    x, y = lote(2048, g=g); p = torch.sigmoid(red(x)); acc = float(((p > 0.5) == (y[:, -1] > 0.5)).float().mean())
log(f'   acierto en evaluacion = {acc:.3f} (azar 0,5)')
