"""Evalúa la prueba de las monedas según 00_protocolo_pista.md. Una sola vez, con todas las redes de la tanda terminadas.
Uso: evaluar_pista.py real <tanda>  |  evaluar_pista.py ensayo      tanda 1 = nivel 3, nivel 2 y trampa; tanda 2 = nivel 1 e intensidad 10"""
import sys, os, json, time, hashlib; sys.path[:0] = ['C:/tscmp/ext_pista', 'C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']
os.environ.update(FILAS='filas_fin.npz', SEG='X21.npy', FINO='fino2.npy')
if not __debug__: raise SystemExit('Prohibido ejecutar con optimización')
import numpy as np, torch, red_micro as RM, redes_rg2, entrenar_micro as T, tia1s_modelo as TM, monedas as M
from evaluar_cs import boot
from entrenar_pista import REDES, P
TANDA = {'1': {'N3q20': range(301, 306), 'N2q20': range(301, 304), 'TRq20': range(301, 304)}, '2': {'N1q20': range(301, 304), 'N3q10': range(301, 304)}}
NP = {'RG': 57819, 'RG-S': 38945, 'RG-Sp': 57803, 'RG-R': 54531, 'GRU2eg': 38121}; MARGEN, MITAD, NADA, ND, B, SB = .0044, .5, .25, 28, 10_000, 20261228
auc = lambda y, z: float(TM.auc(np.asarray(y, np.float64), np.asarray(z, np.float64))); sig = lambda z: 1/(1 + np.exp(-z)); lg = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def veredicto(r, rs, dif, sem, ic):
    """Reglas escritas antes de entrenar. r, rs = parte del premio que recuperan RG y su control; dif = RG - control; sem = diferencias por semilla."""
    if r < NADA: return 'FRACASO'
    if r >= MITAD and dif >= MARGEN and sum(d > 0 for d in sem) >= 4 and ic[0] > 0: return 'EXITO'
    if r >= MITAD and rs >= MITAD: return 'EMPATE'
    return 'SIN CONCLUSION'


def mirada(red, D, f, nivel, valida):
    """Peso que RG pone en la moneda que vale, en las otras y en un segundo lejano cualquiera (memoria de 1 s; media de las cuatro cabezas y de la cabeza que más mira)."""
    W, orig = [], RM.CapaRG.forward
    def fw(self, x, q): o = orig(self, x, q); W.append(o[1].numpy()) if self is red.ls else None; return o
    RM.CapaRG.forward = fw
    try: T.predecir(red, D, f)
    finally: RM.CapaRG.forward = orig
    A = np.concatenate(W)
    if A.ndim != 3: return None
    _, L = M.sorteo(f, nivel); n = np.arange(len(f)); lej = np.stack([A[n, :, 31 - L[n, k]] for k in range(L.shape[1])], 1); bien = lej[n, valida]; r = {'cualquier_segundo_lejano': A[:, :, :21].mean(0).mean().item(), 'moneda_que_vale_por_cabeza': bien.mean(0).tolist(), 'desplazado': [A[n, :, 31 - L[n, valida] + k].mean(0).tolist() for k in range(6)]}
    if L.shape[1] > 1: o = np.ones(L.shape, bool); o[n, valida] = False; r['las_otras_monedas_por_cabeza'] = (lej*o[..., None]).sum(1).mean(0).__truediv__(L.shape[1] - 1).tolist()
    return r


if __name__ == '__main__':
    EN = sys.argv[1:] == ['ensayo']; assert EN or (sys.argv[1] == 'real' and sys.argv[2] in TANDA); ta = '1' if EN else sys.argv[2]; O = 'C:/tscmp/out/ext_pista' + ('_ensayo' if EN else ''); SAL = f'{O}/EVALUACION_{"ENSAYO" if EN else ta}.json'; assert EN or not os.path.exists(SAL), 'ya evaluado'; torch.set_num_threads(int(os.environ.get('HILOS', 10))); t0 = time.time(); R = {'condiciones': {}, 'sha_pesos': {}}
    if not EN: import sellar_pista as SL; man = SL.verificar(); R['manifiesto'] = man
    T.P, T.FIL = P, 'filas_fin.npz'; RM._qf = lambda: np.load(P + '/qf.npy'); z3 = np.load('C:/tscmp/out/ext_rg_tiempo/pred_c3.npz'); S3 = TANDA[ta] if not EN else {c: (301,) for c in M.COND}
    red0 = lambda n, D: RM.CATALOGO[n](D.q9)
    for c, SEM in S3.items():
        if not EN:                                                                        # primero se comprueba que están todas; nada se puntúa a medias
            for n in REDES:
                for s in SEM: b = f'{O}/{c}_{n}_s{s}'; j, k = json.load(open(b + '.json')), json.load(open(b + '.pista.json')); h = hashlib.sha256(open(b + '.pt', 'rb').read()).hexdigest(); assert (j['red'], j['semilla'], j['epocas'], j['parametros'], j['sha_pesos'], k['manifiesto'], k['condicion'], k['ensayo']) == (n, s, 60, NP[n], h, man, c, False), b; R['sha_pesos'][f'{c}_{n}_s{s}'] = h
    for c, SEM in S3.items():
        nivel, q, tr = M.COND[c]; D = M.poner(T.Datos, c, inventadas=EN); D.ne1 = 21; f = D.fm; i = np.arange(len(f))
        if EN: i = np.sort(np.concatenate([np.random.default_rng(int(d)).choice(np.flatnonzero(D.dd[f] == d), 300, replace=False) for d in np.unique(D.dd[f])])); f = f[i]
        y = D.Y[f].astype(np.float64); obi = np.asarray(D.X[f, M.OBI]); _, bit, ga = M.etiqueta(f, D.Yreal[f].astype(int), obi, D.cortes, c); val = M.cual(obi, D.cortes, nivel); todas, _ = M.sorteo(f, nivel); dias = np.unique(D.dd[f]); dp = np.searchsorted(dias, D.dd[f]); assert len(dias) == ND and np.array_equal(z3['f'][i], f)
        p3 = [sig(z3[f'RG_s{s}'][i].astype(np.float64)) for s in (201, 202, 203)]; suelo, techo = (float(np.mean([auc(y, v) for v in w])) for w in (p3, [(1 - q)*v + q*bit for v in p3])); premio = techo - suelo; Pz, a, fila = {}, {}, {}
        sub = np.sort(np.random.default_rng(20261227).choice(len(f), min(len(f), 100_000), replace=False)); Db = M.poner(T.Datos, c, inventadas=EN, borrar=True); Db.ne1 = 21
        for n in REDES:
            for s in SEM:
                r = red0(n, D); assert sum(p.numel() for p in r.parameters()) == NP[n]; b = f'{O}/{c}_{n}_s{s}.pt'
                if not EN or os.path.exists(b): r.load_state_dict(torch.load(b), strict=True)
                z = T.predecir(r, D, f)['z'].astype(np.float64); assert np.isfinite(z).all(); Pz[n, s] = z; a[n, s] = auc(y, z); x = {'auc': a[n, s], 'auc_sin_escribir_las_monedas': auc(y[sub], T.predecir(r, Db, f[sub])['z']), 'auc_misma_muestra': auc(y[sub], z[sub]), 'delata_la_moneda_que_vale': auc(bit, z)}
                if nivel == 3: o = [(todas[:, k][val != k], z[val != k]) for k in range(4)]; x['delata_las_otras'] = float(np.mean([auc(u, v) for u, v in o]))
                if n == 'RG': x['mirada'] = mirada(r, D, f[sub], nivel, val[sub])
                fila[f'{n}_s{s}'] = x; lg(c, n, s, 'puntuada', round(time.time() - t0), 's')
        G = boot(Pz, y, dp, ND, 2, 200 if EN else B, SB); m = lambda d, n: np.mean([d[n, s] for s in SEM], 0); rec = {n: (float(m(a, n)) - suelo)/premio for n in REDES} if not tr else None; dif = {}
        for n in REDES[1:]: g = m(G, 'RG') - m(G, n); dif[f'RG - {n}'] = {'media': float(m(a, 'RG') - m(a, n)), 'ic95': [float(v) for v in np.percentile(g, (2.5, 97.5))], 'por_semilla': [a['RG', s] - a[n, s] for s in SEM]}
        K = {'suelo': suelo, 'techo': techo, 'premio': premio, 'auc_media': {n: float(m(a, n)) for n in REDES}, 'parte_del_premio': rec, 'diferencias': dif, 'redes': fila, 'filas': len(f), 'decide_la_moneda': float(ga.mean())}
        if c == 'N3q20': d = dif['RG - RG-Sp']; K['VEREDICTO'] = 'ENSAYO, sin valor' if EN else veredicto(rec['RG'], rec['RG-Sp'], d['media'], d['por_semilla'], d['ic95'])
        R['condiciones'][c] = K
        if not EN: np.savez_compressed(f'{O}/pred_{c}.npz', f=f, **{f'{n}_s{s}': v.astype(np.float32) for (n, s), v in Pz.items()})
        lg(c, 'listo', json.dumps({k: K[k] for k in ('suelo', 'techo', 'auc_media', 'parte_del_premio')}))
    R['hora'] = time.strftime('%d/%m/%Y %H:%M:%S'); json.dump(R, open(SAL + '.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); os.replace(SAL + '.tmp', SAL); print('ENSAYO_OK' if EN else 'EVALUADO', round((time.time() - t0)/60, 1), 'min')
