"""Curva de tamaño de muestra del banco escalable (paso (a) del plan de la ronda 21, 16/12/2026). No modifica banco_escala.py: lo importa.
El entrenamiento del banco es EN LÍNEA (cada paso genera ejemplos nuevos): N = pasos × lote (lote 32). Sin programa de tasa de aprendizaje, una corrida larga evaluada en puntos de control
equivale a corridas independientes con esos pasos (misma semilla, mismo generador). Se evalúa con los mismos 20 000 ejemplos de prueba (semilla + 777).
Uso: python banco_escala_n.py entrenar --red R --tarea T --p P --semilla S"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import banco_escala as BE

BK = BE.BK
SALIDA = 'C:/tscmp/out/banco_escala_15-12/curva_n'
PUNTOS = (625, 3125, 4000, 9375, 12500)            # N = 20 000; 100 000; 128 000 (el presupuesto del banco); 300 000; 400 000
LOTE = BK.BATCH


def entrenar(args):
    torch.set_num_threads(args.hilos); os.makedirs(SALIDA, exist_ok=True)
    f = f'{SALIDA}/{args.red}_{args.tarea}_p{args.p:.2f}_s{args.semilla}.json'
    if os.path.exists(f):
        BK.log('ya existe', f); return
    torch.manual_seed(args.semilla); net = BK.Envoltura(args.red)
    n_par = sum(q.numel() for q in net.parameters() if q.requires_grad)
    opt = torch.optim.Adam(net.parameters(), lr=BE.LR); rng = np.random.default_rng(args.semilla); t0 = time.time()
    net.train(); puntos = []; hist = []
    for paso in range(max(PUNTOS)):
        x, yn, _ = BE.generar(args.tarea, args.p, rng, LOTE)
        lg = net.logits(x)[:, -1]; loss = F.binary_cross_entropy_with_logits(lg, yn)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), BE.CLIP); opt.step(); net.paso()
        if paso % 500 == 0:
            hist.append((paso, round(float(loss), 4)))
        if paso + 1 in PUNTOS:
            ev = BE.evaluar(net, args.tarea, args.p, args.semilla); net.train()
            puntos.append({'pasos': paso + 1, 'N': (paso + 1) * LOTE, **ev}); print(json.dumps(puntos[-1]), flush=True)
    json.dump({'red': args.red, 'tarea': args.tarea, 'p': args.p, 'semilla': args.semilla, 'parametros': n_par, 'puntos': puntos, 'historial': hist,
               'pared_s': round(time.time() - t0, 1)}, open(f, 'w', encoding='utf-8'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); sub = ap.add_subparsers(dest='cmd', required=True)
    sp = sub.add_parser('entrenar'); sp.add_argument('--hilos', type=int, default=1)
    sp.add_argument('--red', required=True, choices=BE.REDES); sp.add_argument('--tarea', required=True, choices=BE.TAREAS)
    sp.add_argument('--p', type=float, required=True); sp.add_argument('--semilla', type=int, default=BE.SEMILLA_NUEVA); sp.set_defaults(f=entrenar)
    a = ap.parse_args(); a.f(a)
