"""Comprobación sin entrenar de 00_reglas_dudas.md: qué monedas dejan de encontrar las 5 RG de la señal escondida cuando su atención de 1 s ya no elige. Uso: monedas_sin_elegir.py real | ensayo   (ensayo: respuestas inventadas y pocas filas)"""
import sys, os, json, time, math; sys.path[:0] = ['C:/tscmp/ext_dudas', 'C:/tscmp/ext_pista', 'C:/tscmp/ext_rg_tiempo', 'C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']
if not __debug__: raise SystemExit('Prohibido ejecutar con optimización')
import evaluar_tiempo as V, monedas as M, recurrente as RE, numpy as np, torch, torch.nn.functional as F
OP, SEM = 'C:/tscmp/out/ext_pista/', range(301, 306)


def capa(self, x, q):
    """Capa de 1 s de RG. self.cambio: None = la cuenta original; si no, matriz [cabezas, 32] que sustituye a los pesos de todos los ejemplos."""
    B, T, _ = x.shape; h = lambda v: .02 + .48*torch.sigmoid(v); D, W, sd, ss, a = RE.rtslif(self.wi(x), self.wg(x), self.U, self.Ug, self.l0, h(self.rho_d), h(self.rho_s)); val = self.wv(torch.cat([D, W], -1)); b = F.pad(self.rpb, (1, 0)).flip(-1); self.tasa = ss.mean((0, 1))
    k = self.wk(torch.cat([sd, ss], -1)).view(B, T, self.cab, self.dk); A = torch.softmax(torch.einsum('bhd,bthd->bht', self.wq(q).view(B, self.cab, self.dk), k)/math.sqrt(self.dk) + b[None], -1)
    if self.cambio is not None: A = self.cambio[None].expand(B, -1, -1)
    if self.suma is not None: self.suma += A.sum(0).double(); self.n_suma += B
    return torch.einsum('bht,bthc->bhc', A, val.view(B, T, self.cab, -1)).flatten(1), A, torch.cat([D[:, -1], W[:, -1]], -1)


def usa(antes, despues):
    """antes, despues: parte del premio por semilla en una moneda. Regla fijada: pierde al menos la mitad en 4 o más de las 5 semillas."""
    return sum(d <= a/2 for a, d in zip(antes, despues)) >= 4


if __name__ == '__main__':
    assert sys.argv[1:] in (['real'], ['ensayo']); EN = sys.argv[1] == 'ensayo'; SAL = 'C:/tscmp/out/ext_dudas' + ('_ensayo/ENSAYO_MONEDAS.json' if EN else '/MONEDAS_SIN_ELEGIR.json'); assert EN or not os.path.exists(SAL), 'ya hecho'; torch.set_num_threads(int(os.environ.get('HILOS', 12))); t0 = time.time()
    if not EN: import sellar_dudas as SM; SM.verificar()
    V.datos('c3'); D = M.poner(V.T.Datos, 'N3q20'); D.ne1 = 21; f = D.fm; Z, z3 = np.load(OP + 'pred21_N3q20.npz'), np.load('C:/tscmp/out/ext_rg_tiempo/pred_c3.npz'); assert np.array_equal(z3['f'], f); i = np.arange(len(f)) if not EN else np.sort(np.random.default_rng(1).choice(len(f), 40_000, replace=False)); f = f[i]
    obi = np.concatenate([np.asarray(D.X[f[k:k + 400_000], M.OBI]) for k in range(0, len(f), 400_000)]).astype(np.float64); va = M.cual(obi, D.cortes, 3); bit = M.sorteo(f, 3)[0][np.arange(len(f)), va]; y = D.Y[f].astype(np.float64) if not EN else np.random.default_rng(2).integers(0, 2, len(f)).astype(np.float64)
    p3 = [1/(1 + np.exp(-z3[f'RG_s{k}'][i].astype(np.float64))) for k in (201, 202, 203)]; m = [va == k for k in range(4)] + [np.ones(len(f), bool)]; suelo = [np.mean([V.auc2(y[u], p[u]) for p in p3]) for u in m]; techo = [np.mean([V.auc2(y[u], .8*p[u] + .2*bit[u]) for p in p3]) for u in m]; parte = lambda z: [float((V.auc2(y[u], z[u]) - s)/(t - s)) for u, s, t in zip(m, suelo, techo)]
    R = {}; ent = np.sort(np.random.default_rng(20261224).choice(D.ft, 20_000, replace=False)); peor = 0.
    for s in SEM:
        red = V.RM.CATALOGO['RG'](D.q9); red.load_state_dict(torch.load(f'{OP}N3q20_RG_s{s}.pt'), strict=True); L = red.ls; L.cambio, L.suma, L.n_suma = None, torch.zeros(L.cab, 32, dtype=torch.float64), 0; L.forward = capa.__get__(L); V.T.predecir(red, D, ent); perfil = (L.suma/L.n_suma).float(); L.suma = None; assert abs(float(perfil.sum(-1).mean()) - 1) < 1e-4
        c = V.T.predecir(red, D, f[:20_000])['z']; e = float(np.abs(c - Z[f'RG_s{s}'][i][:20_000]).max()); peor = max(peor, e); assert e < 1e-4, ('la copia no reproduce lo guardado', s, e)
        r = {'original': parte(Z[f'RG_s{s}'][i].astype(np.float64))}
        for nom, A in (('perfil medio', perfil), ('pesos iguales', torch.full_like(perfil, 1/32))): L.cambio = A; r[nom] = parte(V.T.predecir(red, D, f)['z'].astype(np.float64))
        R[s] = r; print(time.strftime('%H:%M:%S'), s, 'listo' if EN else {k: [round(100*v) for v in w] for k, w in r.items()}, round(time.time() - t0), 's', flush=True)
    col = lambda nom, k: [R[s][nom][k] for s in SEM]; res = {f'moneda {k + 1}' if k < 4 else 'todas': {nom: {'por_semilla': col(nom, k), 'media': float(np.mean(col(nom, k)))} for nom in ('original', 'perfil medio', 'pesos iguales')} | {'USA SU ATENCIÓN': usa(col('original', k), col('perfil medio', k))} for k in range(5)}
    J = {'resultado': res, 'premio_por_moneda': [float(t - s) for s, t in zip(suelo, techo)], 'filas': len(f), 'mayor_diferencia_de_la_copia': peor, 'hora': time.strftime('%d/%m/%Y %H:%M:%S')}; json.dump(J, open(SAL + '.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); os.replace(SAL + '.tmp', SAL); print('ENSAYO_OK' if EN else json.dumps(J, indent=1, ensure_ascii=False), round((time.time() - t0)/60, 1), 'min')
