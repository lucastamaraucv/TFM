"""E1 (16/12/2026): presupuesto de entrenamiento de LSTM y GRU en el banco escalable. COPIA de banco_escala_o2.entrenar (archivo nuevo, no modifica nada sellado) con dos puntos de evaluación
en la MISMA corrida: 4 000 pasos (el presupuesto original; control de identidad frente a o2\) y 12 500 pasos. Mismo generador, semillas, lote, Adam 2e-3, recorte 0,5 y evaluación de 20 000 ejemplos.
Uso: python banco_e1.py entrenar --red lstm|gru --tarea T --p P --semilla S"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, 'C:/tscmp/sintetico_15-12')
import banco_escala as BE
import banco_escala_o2 as O2
import e1_valida as V

SALIDA = 'C:/tscmp/out/banco_escala_15-12/e1'
PUNTOS = V.PUNTOS


def entrenar(a):
    torch.set_num_threads(1); os.makedirs(SALIDA, exist_ok=True)
    f = f'{SALIDA}/{a.red}_{a.tarea}_p{a.p:.2f}_s{a.semilla}.json'
    if os.path.exists(f):
        if V.leer_valido(f, a.red, a.tarea, a.p, a.semilla) is not None:
            print('ya existe y es válido', f); return
        print('archivo existente inválido, se repite', f)
    torch.manual_seed(a.semilla); net = O2.Rec(a.red); n_par = sum(q.numel() for q in net.parameters() if q.requires_grad)
    opt = torch.optim.Adam(net.parameters(), lr=BE.LR); rng = np.random.default_rng(a.semilla); t0 = time.time(); net.train(); puntos = []
    for paso in range(max(PUNTOS)):
        x, yn, _ = BE.generar(a.tarea, a.p, rng, BE.BATCH)
        lg = net.logits(x)[:, -1]; loss = F.binary_cross_entropy_with_logits(lg, yn)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), BE.CLIP); opt.step()
        if paso + 1 in PUNTOS:
            ev = BE.evaluar(net, a.tarea, a.p, a.semilla); net.train()
            puntos.append({'pasos': paso + 1, 'N': (paso + 1) * BE.BATCH, **ev}); print(json.dumps(puntos[-1]), flush=True)
    res = {'red': a.red, 'tarea': a.tarea, 'p': a.p, 'semilla': a.semilla, 'parametros': n_par, 'puntos': puntos, 'pared_s': round(time.time() - t0, 1)}
    assert V.valida(res, a.red, a.tarea, a.p, a.semilla), 'resultado inválido: no se guarda'
    json.dump(res, open(f, 'w', encoding='utf-8'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('entrenar'); s.add_argument('--red', required=True, choices=['lstm', 'gru']); s.add_argument('--tarea', required=True, choices=BE.TAREAS); s.add_argument('--p', type=float, required=True)
    s.add_argument('--semilla', type=int, required=True); s.set_defaults(f=entrenar)
    a = ap.parse_args(); a.f(a)
