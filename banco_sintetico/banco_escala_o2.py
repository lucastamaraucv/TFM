"""O2 (15/12/2026): LSTM y GRU en las MISMAS tareas sintéticas del banco escalable, con las mismas ventanas, etiquetas, semillas, pasos, lote, optimizador y evaluación.
Modelos del TFM: LSTMUltimoPaso (1 capa, 48 unidades, 11 569 parámetros) y GRUOficial (lineal 10->42 + ReLU, GRU 42, 11 341 parámetros); se leen en el último paso.
Uso: python banco_escala_o2.py entrenar --red lstm|gru --tarea T --p P [--semilla S] [--pasos N] [--salida DIR] | resumen"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, 'C:/tscmp/sintetico_15-12'); sys.path.insert(0, 'C:/tscmp/repo_TS_LIF/src')
import banco_escala as BE
import comparadores as CM
OUT = 'C:/tscmp/out/banco_escala_15-12/o2'


class Rec:
    def __init__(self, nombre):
        self.nombre = nombre; torch.manual_seed(0)
        self.red = CM.LSTMUltimoPaso() if nombre == 'lstm' else CM.GRUOficial()
    def parameters(self): return self.red.parameters()
    def logits(self, x):                                       # [B, T] con el logit en la última posición (igual interfaz que las redes espigantes)
        z = torch.zeros(x.shape[0], x.shape[1]); z[:, -1] = self.red(x); return z
    def train(self): self.red.train()
    def eval(self): self.red.eval()
    def paso(self): pass


def entrenar(a):
    torch.set_num_threads(1); os.makedirs(a.salida, exist_ok=True)
    f = f'{a.salida}/{a.red}_{a.tarea}_p{a.p:.2f}_s{a.semilla}.json'
    if os.path.exists(f):
        print('ya existe', f); return
    torch.manual_seed(a.semilla); net = Rec(a.red); n_par = sum(q.numel() for q in net.parameters() if q.requires_grad)
    opt = torch.optim.Adam(net.parameters(), lr=BE.LR); rng = np.random.default_rng(a.semilla); t0 = time.time(); net.train(); hist = []
    for paso in range(a.pasos):
        x, yn, _ = BE.generar(a.tarea, a.p, rng, BE.BATCH)
        lg = net.logits(x)[:, -1]; loss = F.binary_cross_entropy_with_logits(lg, yn)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), BE.CLIP); opt.step()
        if paso % 200 == 0 or paso == a.pasos - 1:
            hist.append((paso, round(float(loss), 4))); print(paso, round(float(loss), 4), flush=True)
    res = {'red': a.red, 'tarea': a.tarea, 'p': a.p, 'semilla': a.semilla, 'parametros': n_par, 'pasos': a.pasos, **BE.evaluar(net, a.tarea, a.p, a.semilla),
           'pared_s': round(time.time() - t0, 1), 'historial': hist}
    json.dump(res, open(f, 'w', encoding='utf-8'), indent=1); print(json.dumps({k: res[k] for k in ('red', 'tarea', 'p', 'parametros', 'acierto_regla', 'pared_s')}))


def resumen(a):
    L = ['| tarea | p | semilla | red | parámetros | acierto regla | AUC ruido | pared (s) |', '|---|---:|---:|---|---:|---:|---:|---:|']
    filas = [json.load(open(f'{OUT}/{fn}', encoding='utf-8')) for fn in sorted(os.listdir(OUT)) if fn.endswith('.json')]
    for r in sorted(filas, key=lambda r: (r['tarea'], -r['p'], r['semilla'], r['red'])):
        L.append(f"| {r['tarea']} | {r['p']:.2f} | {r['semilla'] % 10} | {r['red']} | {r['parametros']} | {r['acierto_regla']:.3f} | {r['auc_ruidosa']:.4f} | {r['pared_s']:.0f} |")
    open(f'{OUT}/resumen.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('entrenar'); s.add_argument('--red', required=True, choices=['lstm', 'gru']); s.add_argument('--tarea', required=True, choices=BE.TAREAS); s.add_argument('--p', type=float, required=True)
    s.add_argument('--semilla', type=int, default=BE.SEMILLA_NUEVA); s.add_argument('--pasos', type=int, default=4000); s.add_argument('--salida', default=OUT); s.set_defaults(f=entrenar)
    sub.add_parser('resumen').set_defaults(f=resumen)
    a = ap.parse_args(); a.f(a)
