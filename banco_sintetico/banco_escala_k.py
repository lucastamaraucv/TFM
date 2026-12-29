"""Intervención con k filas (15/12/2026). Reentrena SOLO la red con atención con la misma semilla y el mismo presupuesto del banco escalable y evalúa la MISMA red entrenada
con la sustitución de pesos de atención en las últimas k = 1, 10 y 32 filas (uniforme y permutada). Guarda los pesos y compara los logits de k = 10 y k = 32.
Uso: python banco_escala_k.py entrenar --tarea T --p P"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, 'C:/tscmp/sintetico_15-12')
import banco_escala as BE
BK = BE.BK
OUT = 'C:/tscmp/out/banco_escala_15-12/k_filas'


def logits_interv(net, x, interv, k):
    net.eval()
    if interv:
        net.red.attn.intervencion = interv; net.red.attn.filas_intervenidas = k
    try:
        with torch.no_grad():
            lg = torch.cat([net.logits(x[j:j + 250]) for j in range(0, len(x), 250)])[:, -1]
    finally:
        net.red.attn.intervencion = None; net.red.attn.filas_intervenidas = 1
    return lg


def entrenar(a):
    torch.set_num_threads(1); os.makedirs(a.salida, exist_ok=True)
    f = f'{a.salida}/atencion_{a.tarea}_p{a.p:.2f}_s{a.semilla}.json'
    if os.path.exists(f):
        print('ya existe', f); return
    torch.manual_seed(a.semilla); net = BK.Envoltura('atencion')
    opt = torch.optim.Adam(net.parameters(), lr=BE.LR); rng = np.random.default_rng(a.semilla); t0 = time.time(); net.train()
    for paso in range(a.pasos):
        x, yn, _ = BE.generar(a.tarea, a.p, rng, BE.BATCH)
        lg = net.logits(x)[:, -1]; loss = F.binary_cross_entropy_with_logits(lg, yn)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), BE.CLIP); opt.step(); net.paso()
        if paso % 200 == 0 or paso == a.pasos - 1:
            print(paso, round(float(loss), 4), flush=True)
    torch.save(net.red.state_dict(), f.replace('.json', '.pt'))
    x, yn, yl = BE.generar(a.tarea, a.p, np.random.default_rng(a.semilla + 777), BE.N_EVAL)
    base = logits_interv(net, x, None, 1); res = {'tarea': a.tarea, 'p': a.p, 'semilla': a.semilla, 'pared_s': round(time.time() - t0, 1),
                                                  'acierto_regla_normal': float(((base > 0).float() == yl).float().mean()), 'k': {}}
    L = {}
    for k in (1, 10, 32):
        for iv in ('uniforme', 'permutada'):
            lg = logits_interv(net, x, iv, k); L[(k, iv)] = lg
            res['k'][f'{k}_{iv}'] = {'acierto_regla': float(((lg > 0).float() == yl).float().mean()),
                                     'cambio_de_clase_vs_normal': float(((lg > 0) != (base > 0)).float().mean())}
    for iv in ('uniforme', 'permutada'):
        d = (L[(10, iv)] - L[(32, iv)]).abs()
        res['k'][f'dif_logits_10_vs_32_{iv}'] = {'max': float(d.max()), 'media': float(d.mean()), 'cambio_de_clase': float(((L[(10, iv)] > 0) != (L[(32, iv)] > 0)).float().mean())}
    json.dump(res, open(f, 'w', encoding='utf-8'), indent=1); print(json.dumps({k_: v for k_, v in res.items() if k_ != 'k'}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True); sp = sub.add_parser('entrenar')
    sp.add_argument('--tarea', required=True); sp.add_argument('--p', type=float, required=True); sp.add_argument('--semilla', type=int, default=BE.SEMILLA_NUEVA); sp.add_argument('--pasos', type=int, default=BK.PASOS); sp.add_argument('--salida', default=OUT); sp.set_defaults(f=entrenar)
    a = ap.parse_args(); a.f(a)
