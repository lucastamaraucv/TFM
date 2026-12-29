"""Simulador TS-LIF de E20 en un bucle numba COMPLETO (mismas ecuaciones y mismo orden que code/temp_scripts/e20_hf_sim.simular, sin reinicios
ni opciones temporales). Objetivo: E20 a escalas de minutos/ticks (cientos de miles de pasos) dentro de 1 hilo y 2 GB.
- Corriente de canales: canales @ W por TROZOS con numpy (BLAS); el resto del paso, en numba.
- registrar: indices (crecientes) donde se guarda el estado [vd, vs, espigas, c_bn] -> float32 (n_reg, 3N+1).
Prueba de regresion: python e20_rapido.py regresion  (BTC 2 h, 37 420 pasos, frente a simular)."""
import os, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__))
for _p in (AQUI, os.path.join(AQUI, '..', 'temp_scripts'), os.path.join(AQUI, '..')):
    if _p not in sys.path: sys.path.insert(0, _p)
import recursos
import numpy as np
from numba import njit

TS_ALPHA, UMBRAL_RECT = 0.4, 0.1


@njit(cache=True)
def _trozo(c_bn, c_vol, Ican, w, d, u, vd, vs, hist, a1, a2, b1, b2, g1, g2, ka, vth, reg_local, X, j0, ofs):
    N = vd.shape[0]; T = Ican.shape[0]; j = j0
    for tt in range(T):
        for k in range(4, 0, -1): hist[k] = hist[k - 1]
        hist[0] = c_bn[tt]
        fired = np.zeros(N, np.bool_)
        for i in range(N):
            I = 0.0 + hist[d[i]] * w[i]                                  # mismo orden de sumas que simular
            I = I + c_vol[tt] * u[i]
            I = I + Ican[tt, i]
            x = I if I > UMBRAL_RECT else 0.0
            I = TS_ALPHA * x + (1.0 - TS_ALPHA) * x
            vdn = a1[i] * vd[i] + b1[i] * vs[i] + (1.0 - a1[i]) * I       # ec. 4
            sd = vdn >= vth[i]
            if sd: vdn -= g1[i]
            vsn = a2[i] * vs[i] + b2[i] * vdn + (1.0 - a2[i]) * I         # ec. 5
            ss = vsn >= vth[i]
            if ss: vsn -= g2[i]
            vd[i] = vdn; vs[i] = vsn; fired[i] = sd or ss
        if reg_local[tt]:
            for i in range(N):
                X[j, i] = vd[i]; X[j, N + i] = vs[i]; X[j, 2 * N + i] = 1.0 if fired[i] else 0.0
            X[j, 3 * N] = c_bn[tt]; j += 1
    return j


def simular_rapido(r, prm, escala, canales=None, in_seed=0, registrar=None, trozo=20000):
    from e20_hf_sim import pesos
    N = len(prm['alpha1']); K = 0 if canales is None else canales.shape[1]; w, d, u, W = pesos(N, K, in_seed); n = len(r)
    c_raw = np.asarray(r, dtype=np.float64) / escala; c_bn = 2.0 * np.tanh(c_raw / 2.0); c_vol = 2.0 * np.tanh(np.abs(c_raw) / 2.0) - 0.7
    vd = prm['vd0'].astype(np.float64).copy(); vs = prm['vs0'].astype(np.float64).copy(); hist = np.zeros(5)
    P = [prm[k].astype(np.float64) for k in ('alpha1', 'alpha2', 'beta1', 'beta2', 'gamma1', 'gamma2', 'kappa', 'v_th')]
    reg = np.ones(n, bool) if registrar is None else np.zeros(n, bool)
    if registrar is not None: reg[np.asarray(registrar)] = True
    X = np.zeros((int(reg.sum()), 3 * N + 1), dtype=np.float32); j = 0; d = d.astype(np.int64)
    for s in range(0, n, trozo):
        e = min(n, s + trozo)
        Ican = (canales[s:e] @ W) if K else np.zeros((e - s, N))
        j = _trozo(c_bn[s:e], c_vol[s:e], np.ascontiguousarray(Ican, dtype=np.float64), w, d, u, vd, vs, hist, *P, reg[s:e], X, j, s)
    return X, c_bn


def regresion():
    """BTC 2 h (37 420 pasos), canales de E20-A0C, in_seed 0: estados y espigas frente a simular."""
    recursos.limitar()
    import hm_ranking_modelos as H
    from indicadores62 import escalar
    from e20e22_canales import canales
    from e20_hf_sim import simular
    nombre, r, I62, bloques, n_esc, *_ = next(iter(H.series())); i = np.arange(len(r))
    prm = dict(np.load(os.path.join(AQUI, '..', '..', 'logs_ind', 'e20_pd', 'n89', 'params_e20_s701.npz')))
    ch = np.hstack([escalar(I62, i < n_esc), canales(r, [5, 22, 60])]); esc = float(np.std(r[1:n_esc])); N = len(prm['alpha1'])
    t0 = time.process_time(); Xr, _ = simular_rapido(r, prm, esc, canales=ch); t_r = time.process_time() - t0
    t0 = time.process_time(); Xs, _ = simular(r, prm, esc, canales=ch, in_seed=0); t_s = time.process_time() - t0
    esp_r, esp_s = Xr[:, 2 * N:3 * N], Xs[:, 2 * N:3 * N]; acuerdo = float((esp_r == esp_s).mean()); dif = float(np.max(np.abs(Xr[:, :2 * N] - Xs[:, :2 * N])))
    pasos_dif = int((esp_r != esp_s).any(1).sum())
    print(f'cpu rapido {t_r:.1f}s  simular {t_s:.1f}s  aceleracion {t_s / max(t_r, 1e-9):.0f}x | acuerdo de espigas {acuerdo:.6f} | pasos con alguna espiga distinta {pasos_dif} | '
          f'max |dif| potenciales {dif:.2e}', flush=True)
    assert acuerdo > 0.9999 and dif < 1e-3, 'el simulador rapido NO reproduce a simular'
    return {'cpu_rapido_s': t_r, 'cpu_simular_s': t_s, 'acuerdo_espigas': acuerdo, 'pasos_con_espiga_distinta': pasos_dif, 'max_dif_potenciales': dif}


if __name__ == '__main__':
    import json
    if sys.argv[1] == 'regresion':
        out = regresion(); os.makedirs(os.path.join(AQUI, '..', '..', 'logs_cloud', 'e20_rapido'), exist_ok=True)
        json.dump(out, open(os.path.join(AQUI, '..', '..', 'logs_cloud', 'e20_rapido', 'regresion.json'), 'w'), indent=1)
