"""Barrido del número de cabezas de atención con DM = 32 (16/12/2026). Archivo NUEVO: importa banco_cabezas.py (copia registrada) sin modificarlo y le añade las configuraciones d32h1, d32h2, d32h8 y d32h16.
Mismo generador, lote 32, Adam 2e-3, recorte 0,5 y evaluación de 20 000 ejemplos que el banco; 12 500 pasos evaluados en 625, 3 125, 4 000, 9 375 y 12 500.
Uso: python banco_barrido.py entrenar --config d32hN --tarea T --p P --semilla S"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, 'C:/tscmp/sintetico_15-12')
import banco_cabezas as CB
import barrido_valida as V

CB.CONFIGS.update({'d32h1': (32, 1), 'd32h2': (32, 2), 'd32h8': (32, 8), 'd32h16': (32, 16)})
BE, BK = CB.BE, CB.BK
SALIDA = 'C:/tscmp/out/banco_escala_15-12/barrido'
CONFIGS = ('d32h1', 'd32h2', 'd32h4', 'd32h8', 'd32h16')


def entrenar(a):
    torch.set_num_threads(1); os.makedirs(SALIDA, exist_ok=True)
    f = f'{SALIDA}/{a.config}_{a.tarea}_p{a.p:.2f}_s{a.semilla}.json'
    if os.path.exists(f):
        if V.leer_valido(f, a.config, a.tarea, a.p, a.semilla) is not None:
            print('ya existe y es válido', f); return
        print('archivo existente inválido, se repite', f)
    CB.fijar(a.config); torch.manual_seed(a.semilla); net = BK.Envoltura('atencion')
    n_par = sum(q.numel() for q in net.parameters() if q.requires_grad); at = net.red.attn
    assert n_par == V.PARAMETROS[a.config] and at.H == CB.CONFIGS[a.config][1] and at.H * at.dk == 32, (n_par, at.H, at.dk)
    opt = torch.optim.Adam(net.parameters(), lr=BE.LR); rng = np.random.default_rng(a.semilla); t0 = time.time()
    net.train(); puntos = []; hist = []
    for paso in range(max(V.PASOS)):
        x, yn, _ = BE.generar(a.tarea, a.p, rng, V.LOTE)
        lg = net.logits(x)[:, -1]; loss = F.binary_cross_entropy_with_logits(lg, yn)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), BE.CLIP); opt.step(); net.paso()
        if paso % 500 == 0:
            hist.append((paso, round(float(loss), 4)))
        if paso + 1 in V.PASOS:
            ev = BE.evaluar(net, a.tarea, a.p, a.semilla); net.train()
            puntos.append({'pasos': paso + 1, 'N': (paso + 1) * V.LOTE, **ev}); print(json.dumps(puntos[-1]), flush=True)
    res = {'config': a.config, 'cabezas': at.H, 'dk': at.dk, 'tarea': a.tarea, 'p': a.p, 'semilla': a.semilla, 'parametros': n_par, 'puntos': puntos, 'historial': hist, 'pared_s': round(time.time() - t0, 1)}
    assert V.valida(res, a.config, a.tarea, a.p, a.semilla), 'resultado inválido: no se guarda'
    json.dump(res, open(f, 'w', encoding='utf-8'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('entrenar'); s.add_argument('--config', required=True, choices=CONFIGS); s.add_argument('--tarea', required=True, choices=BE.TAREAS)
    s.add_argument('--p', type=float, required=True); s.add_argument('--semilla', type=int, required=True); s.set_defaults(f=entrenar)
    a = ap.parse_args(); a.f(a)
