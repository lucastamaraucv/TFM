"""Prueba de número de cabezas de atención (16/12/2026). COPIA del mecanismo en un archivo nuevo: no modifica la red de la tesis ni ningún archivo sellado.
La red de la tesis es DM=32 y 4 cabezas (dk=8). Aquí se fija DM y NH ANTES de construir la red, solo en este proceso:
  d40h4  = DM 40, 4 cabezas (dk=10)   referencia de la comparación limpia
  d40h10 = DM 40, 10 cabezas (dk=4)   versión con 10 cabezas
  d32h4  = DM 32, 4 cabezas (dk=8)    red de la tesis (control de identidad: debe dar 11 382 parámetros; no se entrena aquí)
Lo demás (generador, pérdida, Adam 2e-3, lote 32, recorte 0,5, evaluación de 20 000 ejemplos, semillas) viene de banco_escala.py (importado, sin cambios).
Entrenamiento EN LÍNEA, evaluado en puntos de control (N = pasos × 32).
Uso: python banco_cabezas.py humo | entrenar --config C --tarea T --p P --semilla S [--pasos N]"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import banco_escala as BE

BK = BE.BK
T2 = BK.T2
SALIDA = 'C:/tscmp/out/banco_escala_15-12/cabezas'
CONFIGS = {'d32h4': (32, 4), 'd40h4': (40, 4), 'd40h10': (40, 10)}
PARAMETROS = {'d32h4': 11382, 'd40h4': 15550, 'd40h10': 16210}   # medidos con el humo antes de lanzar
PUNTOS = (625, 3125, 4000, 9375, 12500)              # N = 20 000; 100 000; 128 000; 300 000; 400 000
LOTE = BK.BATCH


def fijar(config):
    """Fija DM y número de cabezas del módulo ANTES de construir la red (los valores por defecto de AtencionTIA se ligan al definir la clase)."""
    dm, nh = CONFIGS[config]
    T2.DM = dm; T2.NH = nh
    T2.AtencionTIA.__init__.__defaults__ = (dm, nh, T2.TS, T2.ATT, T2.T_CTX)


def entrenar(args):
    torch.set_num_threads(args.hilos); os.makedirs(SALIDA, exist_ok=True)
    f = f'{SALIDA}/{args.config}_{args.tarea}_p{args.p:.2f}_s{args.semilla}.json'
    if os.path.exists(f):
        try:
            json.load(open(f, encoding='utf-8')); print('ya existe', f); return
        except Exception:
            print('archivo existente inválido, se repite', f)
    fijar(args.config); torch.manual_seed(args.semilla); net = BK.Envoltura('atencion')
    n_par = sum(q.numel() for q in net.parameters() if q.requires_grad)
    a_ = net.red.attn
    assert n_par == PARAMETROS[args.config] and a_.H == CONFIGS[args.config][1] and a_.H * a_.dk == CONFIGS[args.config][0], (n_par, a_.H, a_.dk)
    opt = torch.optim.Adam(net.parameters(), lr=BE.LR); rng = np.random.default_rng(args.semilla); t0 = time.time()
    net.train(); puntos = []; hist = []
    for paso in range(args.pasos):
        x, yn, _ = BE.generar(args.tarea, args.p, rng, LOTE)
        lg = net.logits(x)[:, -1]; loss = F.binary_cross_entropy_with_logits(lg, yn)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), BE.CLIP); opt.step(); net.paso()
        if paso % 500 == 0:
            hist.append((paso, round(float(loss), 4)))
        if paso + 1 in PUNTOS and paso + 1 <= args.pasos:
            ev = BE.evaluar(net, args.tarea, args.p, args.semilla); net.train()
            puntos.append({'pasos': paso + 1, 'N': (paso + 1) * LOTE, **ev}); print(json.dumps(puntos[-1]), flush=True)
    res = {'config': args.config, 'dm': CONFIGS[args.config][0], 'cabezas': CONFIGS[args.config][1], 'tarea': args.tarea, 'p': args.p, 'semilla': args.semilla,
           'parametros': n_par, 'pasos': args.pasos, 'puntos': puntos, 'historial': hist, 'pared_s': round(time.time() - t0, 1)}
    res['uniforme'] = BE.evaluar(net, args.tarea, args.p, args.semilla, 'uniforme'); res['permutada'] = BE.evaluar(net, args.tarea, args.p, args.semilla, 'permutada')
    json.dump(res, open(f, 'w', encoding='utf-8'), indent=1)


def humo(args):
    """Control de identidad y causalidad (sin entrenar): parámetros, forma de las cabezas, causalidad de la última posición."""
    ok = True; r = {}
    config = args.config
    fijar(config); torch.manual_seed(1); net = BK.Envoltura('atencion')
    n = sum(q.numel() for q in net.parameters() if q.requires_grad); r['parametros'] = n
    a = net.red.attn; r['H'] = a.H; r['dk'] = a.dk; r['DM'] = T2.DM
    if config == 'd32h4':
        ok &= n == 11382
    ok &= a.H == CONFIGS[config][1] and a.H * a.dk == CONFIGS[config][0]
    x, _, _ = BE.generar('posicional', 1.0, np.random.default_rng(1), 4); net.eval()
    with torch.no_grad():
        l1 = net.logits(x); x2 = x.clone(); x2[:, -1, :] += 3.0; l2 = net.logits(x2)
    r['causal_max_dif'] = float((l1[:, :-1] - l2[:, :-1]).abs().max()); ok &= r['causal_max_dif'] <= 1e-6
    r['finito'] = bool(torch.isfinite(l1).all()); ok &= r['finito']
    r['aprobado'] = bool(ok); print(json.dumps(r)); sys.exit(0 if ok else 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); sub = ap.add_subparsers(dest='cmd', required=True)
    sp = sub.add_parser('humo'); sp.add_argument('--config', required=True, choices=list(CONFIGS)); sp.add_argument('--hilos', type=int, default=1); sp.set_defaults(f=humo)
    sp = sub.add_parser('entrenar'); sp.add_argument('--hilos', type=int, default=1)
    sp.add_argument('--config', required=True, choices=list(CONFIGS)); sp.add_argument('--tarea', required=True, choices=BE.TAREAS)
    sp.add_argument('--p', type=float, required=True); sp.add_argument('--semilla', type=int, default=BE.SEMILLA_NUEVA)
    sp.add_argument('--pasos', type=int, default=4000); sp.set_defaults(f=entrenar)
    a = ap.parse_args(); a.f(a)
