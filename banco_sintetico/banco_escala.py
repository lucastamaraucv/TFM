"""Banco sintético ESCALABLE (15/12/2026): patrón oculto cuyo valor predictivo p se puede subir o bajar.
Extiende el banco del 05/12 SIN modificarlo: importa sus generadores, redes y entrenamiento.
Tareas (10 canales, ventana T = 32, supervisión solo en la última posición):
  posicional  = signo de x[15, 0] (retardo 16, fuera de la lectura de las 10 últimas posiciones). Regla del banco del 05/12.
  repetitivo  = mayoría de signos de x[3, 0], x[11, 0] y x[19, 0] (mismo patrón cada 8 pasos, retardos 12, 20 y 28; todos fuera de la lectura de las 10 últimas).
Valor predictivo p: la etiqueta que se entrena es la regla con probabilidad p y la regla invertida con probabilidad 1 - p (inversión independiente por ejemplo).
  p = 1,0 es la regla pura; p = 0,5 es placebo (la etiqueta no depende de la ventana).
Medidas en la prueba (ejemplos nuevos, semilla + 777):
  acierto_regla = acierto frente a la regla limpia (recuperación del patrón; el máximo es 1,0 aun con p < 1).
  acierto_ruidosa y auc_ruidosa = frente a la etiqueta con ruido (el techo del oráculo se mide, no se supone).
Uso: python banco_escala.py oraculo | humo | entrenar --red R --tarea T --p P --semilla S [--pasos N] | resumen"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

AQUI = os.path.dirname(os.path.abspath(__file__))
BANCO = 'C:/tscmp/worktrees/banco-memoria-sintetico/code/experimentos/banco_memoria_sintetico'
sys.path.insert(0, BANCO)
import banco as BK  # noqa: E402  (importa también el ajuste de presupuesto común y la prueba de atención)

OUT = 'C:/tscmp/out/banco_escala_15-12'
REDES, TT, C, BATCH, LR, CLIP, N_EVAL = BK.REDES, BK.TT, BK.C, BK.BATCH, BK.LR, BK.CLIP, 20000
SEMILLA_NUEVA = 20269001                       # distinta de las del banco del 05/12 (20261022, 20262022, 20263022)
POS_REP = (3, 11, 19)
TAREAS = ('posicional', 'repetitivo', 'lejano', 'mayoria5', 'paridad2', 'tramo11', 'continuo2')
POS_MAY5 = (2, 6, 10, 14, 18)
POS_TRAMO = tuple(range(9, 20))


def _x(rng, n):
    x, _, _ = BK.PA.gen_posicional(rng, n)
    return BK._rellenar(x)


def regla_limpia(tarea, x):
    if tarea == 'posicional':
        return (x[:, 15, 0] > 0).float()
    if tarea == 'lejano':                                   # extremo de la ventana, retardo 31
        return (x[:, 0, 0] > 0).float()
    if tarea == 'mayoria5':                                 # mayoría de cinco posiciones cada 4 pasos
        return (sum(x[:, i, 0] for i in POS_MAY5) > 0).float()
    if tarea == 'paridad2':                                 # composición: cada posición sola no informa
        return ((x[:, 15, 0] > 0) != (x[:, 7, 0] > 0)).float()
    if tarea == 'tramo11':                                  # mayoría de un tramo de 11 posiciones seguidas
        return (sum(x[:, i, 0] for i in POS_TRAMO) > 0).float()
    if tarea == 'continuo2':                                # valores continuos (canal 1): signo de la suma de dos posiciones
        return ((x[:, 15, 1] + x[:, 7, 1]) > 0).float()
    return ((x[:, POS_REP[0], 0] + x[:, POS_REP[1], 0] + x[:, POS_REP[2], 0]) > 0).float()


def generar(tarea, p, rng, n):
    """Devuelve x, etiqueta con ruido, regla limpia (solo última posición)."""
    x = _x(rng, n)
    y = regla_limpia(tarea, x)
    invertir = torch.from_numpy(rng.random(n) >= p)                      # siempre se consume el RNG: las ventanas quedan emparejadas entre valores de p
    yn = torch.where(invertir, 1.0 - y, y)
    return x, yn, y


def auc(puntaje, y):
    """AUC por rangos (empates con rango medio)."""
    s = np.asarray(puntaje, dtype=np.float64); y = np.asarray(y).astype(bool)
    orden = np.argsort(s, kind='mergesort'); r = np.empty(len(s)); r[orden] = np.arange(1, len(s) + 1)
    # rango medio en empates
    ss = s[orden]; i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            r[orden[i:j + 1]] = (i + 1 + j + 1) / 2
        i = j + 1
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def evaluar(net, tarea, p, semilla, intervencion=None):
    x, yn, yl = generar(tarea, p, np.random.default_rng(semilla + 777), N_EVAL)
    net.eval()
    if intervencion and net.nombre == 'atencion':
        net.red.attn.intervencion = intervencion; net.red.attn.filas_intervenidas = 1
    try:
        with torch.no_grad():
            lg = torch.cat([net.logits(x[j:j + 250]) for j in range(0, len(x), 250)])[:, -1]
    finally:
        if net.nombre == 'atencion':
            net.red.attn.intervencion = None
    pred = (lg > 0).float()
    return {'acierto_regla': float((pred == yl).float().mean()), 'acierto_ruidosa': float((pred == yn).float().mean()),
            'auc_ruidosa': auc(lg.numpy(), yn.numpy()), 'auc_regla': auc(lg.numpy(), yl.numpy())}


def entrenar(args):
    torch.set_num_threads(args.hilos); os.makedirs(OUT, exist_ok=True)
    f = f'{OUT}/{args.red}_{args.tarea}_p{args.p:.2f}_s{args.semilla}.json'
    if os.path.exists(f):
        BK.log('ya existe', f); return
    torch.manual_seed(args.semilla); net = BK.Envoltura(args.red)
    n_par = sum(q.numel() for q in net.parameters() if q.requires_grad)
    opt = torch.optim.Adam(net.parameters(), lr=LR); rng = np.random.default_rng(args.semilla); t0, c0 = time.time(), time.process_time(); hist = []
    net.train()
    for paso in range(args.pasos):
        x, yn, _ = generar(args.tarea, args.p, rng, BATCH)
        lg = net.logits(x)[:, -1]; loss = F.binary_cross_entropy_with_logits(lg, yn)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP); opt.step(); net.paso()
        if paso % 200 == 0 or paso == args.pasos - 1:
            hist.append((paso, round(float(loss), 4)))
            print(paso, round(float(loss), 4), flush=True)
    res = {'red': args.red, 'tarea': args.tarea, 'p': args.p, 'semilla': args.semilla, 'parametros': n_par, 'pasos': args.pasos,
           **evaluar(net, args.tarea, args.p, args.semilla), 'pared_s': round(time.time() - t0, 1), 'cpu_s': round(time.process_time() - c0, 1), 'historial': hist}
    if args.red == 'atencion':
        res['uniforme'] = evaluar(net, args.tarea, args.p, args.semilla, 'uniforme'); res['permutada'] = evaluar(net, args.tarea, args.p, args.semilla, 'permutada')
    json.dump(res, open(f, 'w', encoding='utf-8'), indent=1)
    print(json.dumps({k: res[k] for k in ('red', 'tarea', 'p', 'acierto_regla', 'auc_ruidosa', 'pared_s')}), flush=True)


def hacer_oraculo(args):
    r = {}
    for t in TAREAS:
        for p in (1.0, 0.8, 0.65, 0.5):
            x, yn, yl = generar(t, p, np.random.default_rng(7), 200000)
            r[f'{t}_p{p}'] = {'acierto_regla_oraculo': float((regla_limpia(t, x) == yl).float().mean()),
                              'acierto_ruidosa_oraculo': float((regla_limpia(t, x) == yn).float().mean()),
                              'auc_ruidosa_oraculo': auc(regla_limpia(t, x).numpy(), yn.numpy()),
                              'proporcion_subidas_ruidosa': float(yn.mean())}
    print(json.dumps(r, indent=1)); return r


def humo(args):
    torch.set_num_threads(args.hilos); os.makedirs(f'{OUT}/humo', exist_ok=True); res = {'oraculo': hacer_oraculo(args)}; ok = True
    xi, _, yi = generar('repetitivo', 1.0, np.random.default_rng(5), 50000)                   # comprobación independiente: al menos dos de tres posiciones positivas
    cuenta = ((xi[:, 3, 0] > 0).int() + (xi[:, 11, 0] > 0).int() + (xi[:, 19, 0] > 0).int()); ok &= bool(((cuenta >= 2).float() == yi).all())
    res['repetitivo_conteo_independiente'] = True
    xe_, _, ye_ = generar('mayoria5', 1.0, np.random.default_rng(6), 50000)
    ok &= bool((((sum((xe_[:, i, 0] > 0).int() for i in POS_MAY5)) >= 3).float() == ye_).all())
    xe_, _, ye_ = generar('tramo11', 1.0, np.random.default_rng(6), 50000)
    ok &= bool((((sum((xe_[:, i, 0] > 0).int() for i in POS_TRAMO)) >= 6).float() == ye_).all())
    xe_, _, ye_ = generar('paridad2', 1.0, np.random.default_rng(6), 50000)
    ok &= bool(((((xe_[:, 15, 0] * xe_[:, 7, 0]) < 0).float()) == ye_).all())
    # acierto de leer UNA sola posición (atajo) por tarea, medido en 200 000 ejemplos
    atajo = {}
    for t, i, c in (('posicional', 15, 0), ('repetitivo', 3, 0), ('lejano', 0, 0), ('mayoria5', 2, 0), ('paridad2', 15, 0), ('tramo11', 9, 0), ('continuo2', 15, 1)):
        xa, _, ya = generar(t, 1.0, np.random.default_rng(9), 200000); atajo[t] = float(((xa[:, i, c] > 0).float() == ya).float().mean())
    res['atajo_una_posicion'] = atajo
    xe_, _, ye_ = generar('lejano', 1.0, np.random.default_rng(6), 50000); ok &= bool((((xe_[:, 0, 0] > 0).float()) == ye_).all())
    xe_, _, ye_ = generar('continuo2', 1.0, np.random.default_rng(6), 50000); ok &= bool(((((xe_[:, 15, 1] + xe_[:, 7, 1]) > 0).float()) == ye_).all())
    for t in TAREAS:                                                                         # AUC del oráculo = p en cada tarea y p (±0,01)
        for p in (1.0, 0.8, 0.65, 0.5):
            ok &= abs(res['oraculo'][f'{t}_p{p}']['auc_ruidosa_oraculo'] - p) < 0.01
    corr_max = {}
    for t in TAREAS:                                                                         # sin fuga: correlación de la regla con posiciones 22-31 y canales 0-3
        xc, _, yc = generar(t, 1.0, np.random.default_rng(13), 100000)
        corr_max[t] = max(abs(float(np.corrcoef(xc[:, i, c].numpy(), yc.numpy())[0, 1])) for i in range(22, 32) for c in range(4))
        ok &= corr_max[t] < 0.02
    res['correlacion_maxima_posiciones_22_31'] = corr_max
    for t in TAREAS:
        ok &= res['oraculo'][f'{t}_p1.0']['acierto_regla_oraculo'] == 1.0
        ok &= abs(res['oraculo'][f'{t}_p0.5']['auc_ruidosa_oraculo'] - 0.5) < 0.01          # placebo: la etiqueta no depende de la ventana
        ok &= abs(res['oraculo'][f'{t}_p0.8']['acierto_ruidosa_oraculo'] - 0.8) < 0.01
    # sin fuga: la etiqueta no se puede deducir del presente ni de las 10 últimas posiciones
    x, yn, yl = generar('repetitivo', 1.0, np.random.default_rng(11), 100000)
    corr = {f'pos{i}': float(np.corrcoef(x[:, i, 0].numpy(), yl.numpy())[0, 1]) for i in (31, 25, 22, 19, 15, 11, 7, 3)}
    res['correlacion_repetitivo_p1'] = corr; ok &= abs(corr['pos31']) < 0.02 and abs(corr['pos25']) < 0.02 and abs(corr['pos22']) < 0.02
    for nombre, esperado in (('atencion', 11382), ('base', 6710), ('control', 10918)):
        n = sum(q.numel() for q in BK.Envoltura(nombre).parameters() if q.requires_grad); res[f'parametros_{nombre}'] = n; ok &= (n == esperado)
    for nombre in REDES:                                                                       # causalidad de la última posición
        net = BK.Envoltura(nombre); x, _, _ = generar('posicional', 1.0, np.random.default_rng(1), 4); net.eval()
        with torch.no_grad():
            a = net.logits(x); x2 = x.clone(); x2[:, -1, :] += 3.0; b = net.logits(x2)
        ok &= float((a[:, :-1] - b[:, :-1]).abs().max()) <= 1e-6
    res['aprobado'] = bool(ok); json.dump(res, open(f'{OUT}/humo/RESULTADO_HUMO.json', 'w'), indent=1); print('HUMO', 'APROBADO' if ok else 'FALLA'); sys.exit(0 if ok else 1)


def resumen(args):
    L = ['| tarea | p | semilla | red | acierto regla | AUC (etiqueta con ruido) | uniforme / permutada (acierto regla) | pared (s) |', '|---|---:|---:|---|---:|---:|---|---:|']
    filas = []
    for fn in sorted(os.listdir(OUT)):
        if fn.endswith('.json') and '_p' in fn and 'humo' not in fn:
            filas.append(json.load(open(f'{OUT}/{fn}', encoding='utf-8')))
    for r in sorted(filas, key=lambda r: (r['tarea'], -r['p'], r['semilla'], r['red'])):
        ip = f"{r['uniforme']['acierto_regla']:.3f} / {r['permutada']['acierto_regla']:.3f}" if 'uniforme' in r else '—'
        L.append(f"| {r['tarea']} | {r['p']:.2f} | {r['semilla'] % 10} | {r['red']} | {r['acierto_regla']:.3f} | {r['auc_ruidosa']:.4f} | {ip} | {r['pared_s']:.0f} |")
    open(f'{OUT}/resumen.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); sub = ap.add_subparsers(dest='cmd', required=True)
    for nombre, f in (('oraculo', hacer_oraculo), ('humo', humo), ('entrenar', entrenar), ('resumen', resumen)):
        sp = sub.add_parser(nombre); sp.add_argument('--hilos', type=int, default=1); sp.set_defaults(f=f)
        if nombre == 'entrenar':
            sp.add_argument('--red', required=True, choices=REDES); sp.add_argument('--tarea', required=True, choices=TAREAS); sp.add_argument('--p', type=float, required=True)
            sp.add_argument('--semilla', type=int, default=SEMILLA_NUEVA); sp.add_argument('--pasos', type=int, default=BK.PASOS)
    a = ap.parse_args(); a.f(a)
