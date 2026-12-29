"""E3 (17/12/2026): LSTM y GRU en las tareas de contenido y del último instante del banco del 05/12 (memoria asociativa clave-valor y control de información inmediata).
Archivo NUEVO: importa banco.py (05/12) y banco_escala_o2.py sin modificarlos. Mismo generador, semillas del banco (20261022, 20262022, 20263022), 4 000 pasos, lote 32, Adam 2e-3,
recorte 0,5 y evaluación de 2 000 ejemplos (semilla + 777) que las redes espigantes de ese banco.
Uso: python banco_e3.py entrenar --red lstm|gru --tarea contenido|ultimo --semilla S"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, 'C:/tscmp/sintetico_15-12')
import banco_escala_o2 as O2
import e3_valida as V

BK = sys.modules['banco']          # banco.py (05/12), ya importado por banco_escala


def entrenar(a):
    torch.set_num_threads(1); os.makedirs(V.SALIDA, exist_ok=True)
    f = f'{V.SALIDA}/{a.red}_{a.tarea}_s{a.semilla}.json'
    if os.path.exists(f):
        if V.leer_valido(f, a.red, a.tarea, a.semilla) is not None:
            print('ya existe y es válido', f); return
        print('archivo existente inválido, se repite', f)
    torch.manual_seed(a.semilla); net = O2.Rec(a.red); n_par = sum(q.numel() for q in net.parameters() if q.requires_grad)
    opt = torch.optim.Adam(net.parameters(), lr=BK.LR); rng = np.random.default_rng(a.semilla); gen = BK.GEN[a.tarea]; t0 = time.time(); hist = []
    net.train()
    for paso in range(BK.PASOS):
        x, y = gen(rng, BK.BATCH); lg = net.logits(x)[:, -1]; loss = F.binary_cross_entropy_with_logits(lg, y[:, -1])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), BK.CLIP); opt.step()
        if paso % 200 == 0 or paso == BK.PASOS - 1:
            hist.append((paso, round(float(loss), 4)))
    xe, ye = gen(np.random.default_rng(a.semilla + 777), BK.N_EVAL)
    res = {'red': a.red, 'tarea': a.tarea, 'semilla': a.semilla, 'parametros': n_par, 'pasos': BK.PASOS, 'acierto_ultima': BK.acierto(net, xe, ye),
           'pared_s': round(time.time() - t0, 1), 'perdida_final': hist[-1][1], 'historial': hist}
    if not V.valida(res, a.red, a.tarea, a.semilla):
        raise ValueError('resultado inválido: no se guarda')
    json.dump(res, open(f, 'w', encoding='utf-8'), indent=1); print(json.dumps({k: res[k] for k in ('red', 'tarea', 'semilla', 'acierto_ultima', 'pared_s')}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('entrenar'); s.add_argument('--red', required=True, choices=['lstm', 'gru']); s.add_argument('--tarea', required=True, choices=list(V.TAREAS))
    s.add_argument('--semilla', type=int, required=True); s.set_defaults(f=entrenar)
    a = ap.parse_args(); a.f(a)
