"""RG pieza por pieza (00_regla.md). Solo lectura de redes ya entrenadas. Uso: piezas.py ensayo | real"""
import sys, os, json, time, math, hashlib; sys.path[:0] = ['C:/tscmp/ext_rg_tiempo', 'C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']
import psutil; psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS); H = int(os.environ.get('HILOS', 4)); os.environ['NUMBA_NUM_THREADS'] = str(H)
import evaluar_tiempo as V, numpy as np, torch, torch.nn.functional as F, recurrente as RE; torch.set_num_threads(H)
SAL = 'C:/tscmp/out/ext_piezas'; SEM = (201, 202, 203); A = lambda x: x.mean(0, keepdim=True)
PIEZAS = ('presente', 'memoria_1s', 'memoria_100ms', 'dos_memorias', 'ultimo_estado', 'lectura_atencion', 'atencion_igual', 'atencion_1s_igual', 'atencion_100ms_igual', 'atencion_sin_contenido', 'olvido_fijo', 'recurrencia', 'compuertas_fijas', 'correccion', 'memoria_al_presente', 'segunda_capa', 'potenciales_presente', 'dendrita', 'soma', 'once_rasgos', 'datos_100ms')


def neuronas(m, x, an, M, tag, f):
    I, g, U, Ug, l0 = m.wi(x), m.wg(x), m.U, m.Ug, m.l0
    if an == 'olvido_fijo': g, Ug, l0 = torch.zeros_like(g), Ug*0, torch.logit(M[tag + 'a'])
    if an == 'recurrencia': I, g, U, Ug = I + M[tag + 'Us'], g + M[tag + 'Ugs'], U*0, Ug*0
    return RE.rtslif(I, g, U, Ug, l0, f(m.rho_d), f(m.rho_s))


RECALCULA = {'olvido_fijo', 'recurrencia', 'once_rasgos', 'datos_100ms'}      # solo estas piezas cambian las neuronas de memoria; las demas reutilizan el paso sin anular del mismo lote


def capa(m, x, q, an, M, tag, G, C):
    """CapaRG.forward con una pieza anulada. G guarda las señales medias cuando se piden."""
    B, T, _ = x.shape; f = lambda r: .02 + .48*torch.sigmoid(r); guardado = C is not None and an not in RECALCULA and tag in C
    if guardado: D, Vv, sd, ss, a = C[tag]
    else: D, Vv, sd, ss, a = neuronas(m, x, an, M, tag, f)
    if C is not None and an is None: C[tag] = D, Vv, sd, ss, a
    if G is not None: s = torch.cat([sd, ss], -1); s = torch.cat([torch.zeros_like(s[:, :1]), s[:, :-1]], 1); G.update({tag + 'a': a.mean((0, 1)), tag + 'Us': (s @ m.U.t()).mean(0, keepdim=True), tag + 'Ugs': (s @ m.Ug.t()).mean(0, keepdim=True), tag + 'D': A(D), tag + 'V': A(Vv), tag + 'aj': a, tag + 'sd': sd.mean((0, 1)), tag + 'ss': ss.mean((0, 1))})
    if an == 'dendrita': D = M[tag + 'D'].expand_as(D)
    if an == 'soma': Vv = M[tag + 'V'].expand_as(Vv)
    val = m.wv(torch.cat([D, Vv], -1)); b = F.pad(m.rpb, (1, 0)).flip(-1)[None]; k = m.wk(torch.cat([sd, ss], -1)).view(B, T, m.cab, m.dk); c = torch.einsum('bhd,bthd->bht', m.wq(q).view(B, m.cab, m.dk), k)/math.sqrt(m.dk)
    if an == 'atencion_sin_contenido': c = c*0
    W = torch.softmax(c + b, -1)
    if an in ('atencion_igual', 'atencion_1s_igual' if tag == 's' else 'atencion_100ms_igual'): W = torch.full_like(W, 1/T)
    return torch.einsum('bht,bthc->bhc', W, val.view(B, T, m.cab, -1)).flatten(1), W, torch.cat([D[:, -1], Vv[:, -1]], -1)


def adelante(r, X, xf, an=None, M=None, G=None, C=None):
    """RG.forward con la pieza `an` anulada (M = medias de entrenamiento)."""
    if an == 'once_rasgos': X = torch.cat([X[..., :10], M['X11'].expand(*X.shape[:2], 11)], -1)
    if an == 'datos_100ms': xf = M['xf'].expand_as(xf)
    x = X[:, -1]; q = torch.cat([x, xf[:, -1]], -1); rs, As, es = capa(r.ls, X, q, an, M, 's', G, C); rr, Ar, er = capa(r.lr, xf, q, an, M, 'r', G, C); E = C['E'] if C is not None and 'E' in C and an != 'datos_100ms' else r.codificar_2(x[:, :10], xf)
    if C is not None and an is None: C['E'] = E
    if G is not None: G.update({'rs': A(rs), 'es': A(es), 'rr': A(rr), 'er': A(er), 'E': E.mean((0, 1), keepdim=True), 'X11': X[..., 10:].mean((0, 1)), 'xf': xf.mean((0, 1)), 'As': As, 'Ar': Ar})
    e = lambda k, v: M[k].expand_as(v)
    if an in ('memoria_1s', 'dos_memorias', 'lectura_atencion'): rs = e('rs', rs)
    if an in ('memoria_100ms', 'dos_memorias', 'lectura_atencion'): rr = e('rr', rr)
    if an in ('memoria_1s', 'dos_memorias', 'ultimo_estado'): es = e('es', es)
    if an in ('memoria_100ms', 'dos_memorias', 'ultimo_estado'): er = e('er', er)
    if an == 'presente': E = e('E', E)
    c = torch.cat([es, rs, er, rr], -1); ent = r.wc(c)
    if G is not None: G['ent'] = A(ent)
    if an == 'memoria_al_presente': ent = e('ent', ent)
    v1, P1 = r.capa_v(r.w1(E) + ent[:, None]); v2, P2 = r.capa_v(r.w2(P1)); p = P2.mean(1)
    if G is not None: G.update({'v1': A(v1), 'v2': A(v2), 'p': A(p), 'tE': E.mean((0, 1)), 'tP1': P1.mean((0, 1)), 'tP2': P2.mean((0, 1))})
    if an in ('segunda_capa', 'potenciales_presente'): v2 = e('v2', v2)
    if an == 'potenciales_presente': v1 = e('v1', v1)
    if an == 'segunda_capa': p = e('p', p)
    z0 = r.lec(torch.cat([E.mean(1), P1.mean(1), p, v1, v2, c], -1)).squeeze(-1)
    t = lambda y, u, k: (torch.sigmoid(k(torch.cat([p, y], -1)).squeeze(-1)), (F.normalize(u(p), dim=-1, eps=1e-6)*y).sum(-1)); (l1, h1), (l2, h2) = t(rs, r.us, r.cs), t(rr, r.ur, r.cr)
    if G is not None: G.update({'l1': l1.mean(), 'l2': l2.mean(), 'd1': (l1*h1).mean(), 'd2': (l2*h2).mean(), 'l1j': l1, 'l2j': l2, 'd1j': l1*h1, 'd2j': l2*h2, 'z0j': z0})
    if an == 'compuertas_fijas': l1, l2 = M['l1'], M['l2']
    return z0 + (M['d1'] + M['d2'] if an == 'correccion' else l1*h1 + l2*h2)


if __name__ == '__main__':
    EN = sys.argv[1:] == ['ensayo']; assert EN or sys.argv[1:] == ['real']; FS = SAL + '/PIEZAS.json'; assert EN or not os.path.exists(FS), 'ya hecho'; t0 = time.time(); log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)
    D = V.datos('c3'); D.ne1 = 21; z = np.load('C:/tscmp/out/ext_rg_tiempo/pred_c3.npz'); assert np.array_equal(z['f'], D.fm); rng = np.random.default_rng(25); ent = np.sort(rng.choice(D.ft, 20_000, replace=False)); q = np.sort(rng.choice(len(D.fm), 200_000, replace=False)); q = q[::50] if EN else q; f = D.fm[q]; y = D.Y[f].astype(np.float64); y = np.random.default_rng(2).integers(0, 2, len(f)).astype(np.float64) if EN else y
    R, X = {'filas': len(f), 'auc': {}, 'caida': {}, 'sha_pesos': {}}, {}
    for s in SEM[:1] if EN else SEM:
        b = f'C:/tscmp/out/ext_rg_tiempo/c3_RG_s{s}'; red = V.RM.CATALOGO['RG'](D.q9); red.load_state_dict(torch.load(b + '.pt'), strict=True); red.eval(); R['sha_pesos'][s] = hashlib.sha256(open(b + '.pt', 'rb').read()).hexdigest(); assert R['sha_pesos'][s] == json.load(open(b + '.json'))['sha_pesos']
        with torch.inference_mode():
            Xe, Fe, _ = D.lote(ent); M = {}; adelante(red, Xe, Fe, G=M); P = {k: [] for k in (None, *PIEZAS)}
            for i in range(0, len(f), 4096):
                a, c, _ = D.lote(f[i:i + 4096])
                if i == 0: e = float((adelante(red, a, c) - red(a, c)).abs().max()); log('red', s, 'error máximo frente a la original', f'{e:.1e}'); assert e < 1e-4
                C = {}
                for k in P: P[k].append(adelante(red, a, c, k, M, C=C).numpy())
                if i in (0, 40960, 102400): log('filas', i + len(a), round(time.time() - t0), 's')
        P = {k: np.concatenate(v).astype(np.float64) for k, v in P.items()}; o = z[f'RG_s{s}'][q].astype(np.float64); log('error máximo frente a lo guardado', f'{np.abs(P[None] - o).max():.1e}'); a0 = V.auc2(y, P[None]); assert abs(a0 - V.auc2(y, o)) < 1e-6; R['auc'][s] = {'entera': a0} | {k: V.auc2(y, P[k]) for k in PIEZAS}; R['caida'][s] = {k: a0 - R['auc'][s][k] for k in PIEZAS}; log('red', s, 'medida', round(time.time() - t0), 's')
        n = lambda v: [round(float(u), 5) for u in np.asarray(v).ravel()]; cu = lambda v: n(np.quantile(np.asarray(v), (.05, .25, .5, .75, .95))); X[s] = {}
        for t, dt, m in (('s', 1., red.ls), ('r', .1, red.lr)):
            a = M[t + 'a'].numpy(); aj = M[t + 'aj'].numpy(); W = M['A' + t].numpy(); X[s][t] = {'semivida_s_por_neurona': n(np.log(.5)/np.log(a)*dt), 'olvido_desv_dentro_de_neurona': n(aj.std((0, 1))), 'olvido_p5_p95_por_neurona': [n(np.quantile(aj[..., j], (.05, .95))) for j in range(a.size)], 'peso_medio_por_retardo': n(W.mean((0, 1))[::-1]), 'peso_por_cabeza_y_retardo': [n(W[:, h].mean(0)[::-1]) for h in range(4)], 'pasos_efectivos': cu(np.exp(-(W*np.log(np.maximum(W, 1e-12))).sum(-1))), 'peso_maximo': cu(W.max(-1)), 'variacion_del_peso_entre_ejemplos': n(W.std(0).mean(0)[::-1]), 'espigas_dendrita': cu(M[t + 'sd']), 'espigas_soma': cu(M[t + 'ss']), 'norma_U': float(m.U.norm()), 'norma_Ug': float(m.Ug.norm())}
        X[s] |= {'compuerta_1s': cu(M['l1j']), 'compuerta_100ms': cu(M['l2j']), 'desv_z0': float(M['z0j'].std()), 'desv_correccion_1s': float(M['d1j'].std()), 'desv_correccion_100ms': float(M['d2j'].std()), 'espigas_codigo': cu(M['tE']), 'espigas_capa1': cu(M['tP1']), 'espigas_capa2': cu(M['tP2']), 'mudas_capa1': int((M['tP1'] < .001).sum()), 'mudas_capa2': int((M['tP2'] < .001).sum()), 'mudas_mem_1s': int((M['sss'] < .001).sum()), 'mudas_mem_100ms': int((M['rss'] < .001).sum())}
    R['media'] = {k: float(np.mean([v[k] for v in R['caida'].values()])) for k in PIEZAS}; R['radiografia'] = X; R['regla'] = hashlib.sha256(open('C:/tscmp/ext_piezas/00_regla.md', 'rb').read()).hexdigest(); R['programa'] = hashlib.sha256(open(__file__, 'rb').read()).hexdigest(); R['hora'] = time.strftime('%d/%m/%Y %H:%M:%S'); fs = SAL + '/ENSAYO.json' if EN else FS; json.dump(R, open(fs + '.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); os.replace(fs + '.tmp', fs); log('FIN', round((time.time() - t0)/60, 1), 'min')
