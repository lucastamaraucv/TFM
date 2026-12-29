"""Etapa 1 de 00_protocolo_tiempo.md: RG contra RG-S y RG-Sp en 84 días (tres cortes). Se ejecuta UNA vez y solo cuando existen las 27 redes.
Uso: evaluar_tiempo.py real       evaluación real: deja un cerrojo con las huellas de entrada; si el equipo falla, solo se puede repetir con las MISMAS entradas y queda anotado
     evaluar_tiempo.py ensayo     prueba del programa con etiquetas inventadas y redes sin entrenar"""
import sys, os, json, time, hashlib, math; sys.path[:0] = ['C:/tscmp/ext_rg_tiempo', 'C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']
os.environ.update(SEG='X21.npy', FINO='fino2.npy')                                    # antes de importar entrenar_micro, que los lee del entorno
if not __debug__: raise SystemExit('Prohibido ejecutar con optimización')
import numpy as np, torch, torch.nn.functional as F
import red_micro as RM, redes_rg, entrenar_micro as T, tia1s_modelo as TM, recurrente as RE
from evaluar_cs import boot
O, CO, SEM, RED, EP, ND, B = 'C:/tscmp/out/ext_rg_tiempo', ('c1', 'c2', 'c3'), (201, 202, 203), ('RG', 'RG-S', 'RG-Sp'), 60, 28, 10_000
SB = {'c1': 20261231, 'c2': 20261232, 'c3': 20261233}; UMB = {'RG-Sp': .0005, 'RG-S': .001}; NP = {'RG': 57819, 'RG-S': 38945, 'RG-Sp': 57803}; TR = {'c1': ('2023-07-31', '2023-08-02', '2023-08-29'), 'c2': ('2023-08-31', '2023-09-02', '2023-09-29'), 'c3': ('2023-09-30', '2023-10-02', '2023-10-29')}
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest(); lg = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True); ORIG, MODO = RM.CapaRG.forward, {'A': None, 'err': 0., 'suma': 0.}


def fw(self, x, q):
    """La capa con atención de RG con los pesos cambiados después de entrenar. MODO None = la original, sin tocar."""
    if MODO['A'] is None: return ORIG(self, x, q)
    n, Tm, _ = x.shape; h = lambda v: .02 + .48*torch.sigmoid(v); D, V, sd, ss, a = RE.rtslif(self.wi(x), self.wg(x), self.U, self.Ug, self.l0, h(self.rho_d), h(self.rho_s)); val = self.wv(torch.cat([D, V], -1)); b = F.pad(self.rpb, (1, 0)).flip(-1); self.tasa = ss.mean((0, 1))
    k = self.wk(torch.cat([sd, ss], -1)).view(n, Tm, self.cab, self.dk); A = torch.softmax(torch.einsum('bhd,bthd->bht', self.wq(q).view(n, self.cab, self.dk), k)/math.sqrt(self.dk) + b[None], -1)
    if MODO['A'] == 'uniformes': A = torch.full_like(A, 1/Tm)
    elif MODO['A'] == 'permutados': A0 = A; A = A.gather(-1, torch.rand(n, 1, Tm, generator=MODO['g']).argsort(-1).expand_as(A)); MODO['err'] = max(MODO['err'], float((A.sort(-1)[0] - A0.sort(-1)[0]).abs().max()))
    else: assert MODO['A'] == 'copia'                                                   # misma cuenta sin cambiar nada: tiene que dar lo mismo que la red original
    MODO['suma'] = max(MODO['suma'], float((A.sum(-1) - 1).abs().max())); return torch.einsum('bht,bthc->bhc', A, val.view(n, Tm, self.cab, -1)).flatten(1), A, torch.cat([D[:, -1], V[:, -1]], -1)


def datos(c):
    P = f'C:/datos_tslif/micro_corte/{c}'; T.P, T.FIL = P, 'filas_fin.npz'; RM._qf = lambda: np.load(P + '/qf.npy'); D = T.Datos(); D.ne1 = 21; d = lambda g: [str(D.nom[k]) for k in np.unique(D.dd[g])]; a, e0, e1 = TR[c]
    assert max(d(D.ft)) == a and min(d(D.fm)) == e0 and max(d(D.fm)) == e1 and len(d(D.fm)) == ND and np.isin(D.fp, D.ft).all() and len(np.unique(D.fm)) == len(D.fm), c; return D


def auc2(y, z):
    assert 0 < y.sum() < len(y) and np.isfinite(z).all(), 'falta una clase o hay valores no finitos'; return float(TM.auc(y, z))


def contraste(a, G, r, u, c97=(1.25, 98.75)):
    """a[c, red, semilla] = AUC; G[c][red, semilla] = réplicas. Media de las nueve diferencias."""
    d = np.array([[a[c, 'RG', s] - a[c, r, s] for s in SEM] for c in CO]); g = np.mean([np.mean([G[c]['RG', s] - G[c][r, s] for s in SEM], 0) for c in CO], 0); ic = [float(v) for v in np.percentile(g, c97)]; m = float(d.mean())
    return {'media': m, 'ic97_5': ic, 'por_semilla': d.mean(0).tolist(), 'por_corte': d.mean(1).tolist(), 'ic97_5_por_corte': {c: [float(v) for v in np.percentile(np.mean([G[c]['RG', s] - G[c][r, s] for s in SEM], 0), c97)] for c in CO}, 'umbral': u, 'CUMPLE': bool(m >= u and (d.mean(0) > 0).all() and ic[0] > 0), 'positiva_en_los_tres_cortes': bool((d.mean(1) > 0).all())}


if __name__ == '__main__':
    assert sys.argv[1:] in (['real'], ['ensayo']), 'uso: real | ensayo'; EN = sys.argv[1] == 'ensayo'; SAL = O + ('/ENSAYO.json' if EN else '/EVALUACION_TIEMPO.json'); assert EN or not os.path.exists(SAL), 'ya evaluado'; torch.set_num_threads(int(os.environ.get('HILOS', 12))); t0 = time.time(); H, a, G, res, aud = {}, {}, {}, {}, {}
    if not EN:
        import sellar_tiempo as SL; mani = SL.verificar(); CER = O + '/CERROJO.json'
        for c in CO:
            for n in RED:
                for s in SEM: b = f'{O}/{c}_{n}_s{s}'; j = json.load(open(b + '.json')); assert (j['red'], j['semilla'], j['epocas'], j['lr'], j['parametros'], j['filas'], j['seg'], j['fino'], j['sha_pesos']) == (n, s, EP, .002, NP[n], 'filas_fin.npz', 'X21.npy', 'fino2.npy', sha(b + '.pt')) and [h[0] for h in j['historial_parada']] == list(range(5, 61, 5)), b; k = json.load(open(b + '.corte.json')); assert (k['corte'], k['red'], k['semilla'], k['manifiesto'], k['sha_pesos']) == (c, n, s, mani, j['sha_pesos']) and k['datos'] == {x: SL.anotadas()[f'C:/datos_tslif/micro_corte/{c}/{x}'] for x in SL.DAT}, b; RM._qf = lambda: np.zeros((56, 5), np.float32) + np.arange(5.); RM.CATALOGO[n](np.zeros((10, 9), np.float32) + np.arange(9.)).load_state_dict(torch.load(b + '.pt'), strict=True); H[f'{c}_{n}_s{s}'] = j['sha_pesos']
        ent = hashlib.sha256(json.dumps([mani, H], sort_keys=True).encode()).hexdigest()
        try: g = os.open(CER, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(g, json.dumps({'entradas': ent, 'inicios': [time.strftime('%d/%m/%Y %H:%M:%S')]}).encode()); os.close(g)
        except FileExistsError:
            import psutil; k = json.load(open(CER)); assert os.environ.get('RECUPERAR') == '1' and k['entradas'] == ent and not [p for p in psutil.process_iter(['cmdline']) if p.pid not in (os.getpid(), os.getppid()) and any('evaluar_tiempo.py' in x for x in (p.info['cmdline'] or []))], 'evaluación ya empezada'; k['inicios'].append(time.strftime('%d/%m/%Y %H:%M:%S')); json.dump(k, open(CER, 'w'))
    RM.CapaRG.forward = fw
    for c in CO:
        D = datos(c); f = D.fm if not EN else np.sort(np.concatenate([np.random.default_rng(k).choice(D.fm[D.dd[D.fm] == k], 300, replace=False) for k in np.unique(D.dd[D.fm])])); y = D.Y[f].astype(np.float64); y = np.random.default_rng(1).integers(0, 2, len(f)).astype(np.float64) if EN else y; dias = np.unique(D.dd[f]); dp = np.searchsorted(dias, D.dd[f]); P, au = {}, {}
        sub = np.sort(np.random.default_rng(20261223).choice(len(f), min(200_000, len(f)), replace=False)); obi = np.asarray(D.X[f][:, 4]).astype(np.float64); deb = np.abs(obi) < .5
        for n in RED:
            for s in SEM:
                red = RM.CATALOGO[n](D.q9); assert sum(p.numel() for p in red.parameters()) == NP[n]
                if not EN: red.load_state_dict(torch.load(f'{O}/{c}_{n}_s{s}.pt'), strict=True)
                MODO['A'] = None; P[n, s] = T.predecir(red, D, f)['z'].astype(np.float64); assert np.isfinite(P[n, s]).all(); a[c, n, s] = float(TM.auc(y, P[n, s])); aud[f'{c}_{n}_s{s}'] = {'bce': T.bce(P[n, s], y)}
                if n == 'RG':
                    v = {}
                    for m in ('copia', 'uniformes', 'permutados'):
                        g = sub[:20_000] if m == 'copia' else sub; MODO.update(A=m, g=torch.Generator().manual_seed(s), err=0., suma=0.); z = T.predecir(red, D, f[g])['z']; MODO['A'] = None; assert MODO['err'] < 1e-6 and MODO['suma'] < 1e-4, (m, MODO['err'], MODO['suma'])
                        if m == 'copia': assert np.abs(z - P[n, s][g]).max() < 1e-4, 'la copia de la atención no reproduce la red'
                        else: v[m] = float(TM.auc(y[g], z))
                    v['aprendidos'] = float(TM.auc(y[sub], P[n, s][sub])); aud[f'{c}_{n}_s{s}']['pesos'] = v
                lg(c, n, s, 'puntuada', round(time.time() - t0), 's')
        for n in RED: P[n, 'ens'] = np.mean([1/(1 + np.exp(-P[n, s])) for s in SEM], 0); a[c, n, 'ens'] = float(TM.auc(y, P[n, 'ens']))
        P['OBI', 0] = obi; a[c, 'OBI', 0] = auc2(y, obi); G[c] = boot(P, y, dp, ND, 2, B, SB[c]); assert all(np.isfinite(v).all() for v in G[c].values())
        gd = {}; k2 = [(n, s) for n in ('RG', 'RG-Sp') for s in SEM]                      # subgrupos por desequilibrio, mismos sorteos de días
        for nom, m in (('debil', deb), ('resto', ~deb)): gd[nom] = {'n': int(m.sum()), 'auc': {f'{n}_s{s}': auc2(y[m], P[n, s][m]) for n, s in k2}, 'G': boot({k: P[k][m] for k in k2}, y[m], dp[m], ND, 2, B, SB[c])}
        assert all(np.isfinite(v).all() for q in gd.values() for v in q['G'].values()); sem7 = np.arange(ND)//7; blo = {r: [float(np.mean([auc2(y[sem7[dp] == b], P['RG', s][sem7[dp] == b]) - auc2(y[sem7[dp] == b], P[r, s][sem7[dp] == b]) for s in SEM])) for b in range(4)] for r in UMB}
        dia = {r: [float(np.mean([auc2(y[dp == d], P['RG', s][dp == d]) - auc2(y[dp == d], P[r, s][dp == d]) for s in SEM])) for d in range(ND)] for r in UMB}
        res[c] = {'filas': len(f), 'dias': [str(D.nom[d]) for d in dias], 'bloques_7_dias': blo, 'filas_por_bloque': [{'filas': int((sem7[dp] == b).sum()), 'subidas': int(y[sem7[dp] == b].sum()), 'bajadas': int((1 - y[sem7[dp] == b]).sum())} for b in range(4)], 'por_dia': dia, 'obi': gd}
        if not EN: np.savez_compressed(f'{O}/pred_{c}.npz', f=f, **{f'{n}_s{s}': v.astype(np.float32) for (n, s), v in P.items() if n != 'OBI'})
        lg(c, 'listo')
    K = {f'RG - {r}': contraste(a, G, r, u) for r, u in UMB.items()}; ic = lambda g: [float(v) for v in np.percentile(g, (2.5, 97.5))]
    v = {q: float(np.mean([[res[c]['obi'][q]['auc'][f'RG_s{s}'] - res[c]['obi'][q]['auc'][f'RG-Sp_s{s}'] for s in SEM] for c in CO])) for q in ('debil', 'resto')}; gv = {q: np.mean([np.mean([res[c]['obi'][q]['G']['RG', s] - res[c]['obi'][q]['G']['RG-Sp', s] for s in SEM], 0) for c in CO], 0) for q in v}
    ob = {'ventaja RG - RG-Sp': v, 'ic95': {q: ic(g) for q, g in gv.items()}, 'debil - resto': v['debil'] - v['resto'], 'debil - resto ic95': ic(gv['debil'] - gv['resto'])}; [res[c]['obi'][q].pop('G') for c in CO for q in v]
    en = {f'RG - {r}': {'media': float(np.mean([a[c, 'RG', 'ens'] - a[c, r, 'ens'] for c in CO])), 'ic97_5': [float(x) for x in np.percentile(np.mean([G[c]['RG', 'ens'] - G[c][r, 'ens'] for c in CO], 0), (1.25, 98.75))]} for r in UMB}
    pe = {m: float(np.mean([aud[f'{c}_RG_s{s}']['pesos'][m] for c in CO for s in SEM])) for m in ('aprendidos', 'uniformes', 'permutados')}; pe |= {f'{m} - aprendidos': {'media': pe[m] - pe['aprendidos'], 'por_red': [aud[f'{c}_RG_s{s}']['pesos'][m] - aud[f'{c}_RG_s{s}']['pesos']['aprendidos'] for c in CO for s in SEM]} for m in ('uniformes', 'permutados')}
    go = np.mean([np.mean([G[c]['RG', s] for s in SEM], 0) - G[c]['OBI', 0] for c in CO], 0); rob = {'media': float(np.mean([np.mean([a[c, 'RG', s] for s in SEM]) - a[c, 'OBI', 0] for c in CO])), 'ic95': ic(go)}
    R = {'contrastes': K, 'RG - regla del desequilibrio': rob, 'auc_media': {n: {c: float(np.mean([a[c, n, s] for s in SEM])) for c in CO} | {'media': float(np.mean([a[c, n, s] for s in SEM for c in CO]))} for n in RED} | {'OBI': {c: a[c, 'OBI', 0] for c in CO}}, 'ensamble': en, 'auc_ensamble': {n: {c: a[c, n, 'ens'] for c in CO} for n in RED}, 'dias_a_favor': {r: int(sum(x > 0 for c in CO for x in res[c]['por_dia'][r])) for r in UMB}, 'bloques_a_favor': {r: int(sum(x > 0 for c in CO for x in res[c]['bloques_7_dias'][r])) for r in UMB}, 'pesos_de_atencion_RG': pe, 'desequilibrio': ob, 'auc': {f'{c}_{n}_s{s}': v for (c, n, s), v in a.items()}, 'cortes': res, 'auditoria': aud, 'sha_pesos': H, 'hora': time.strftime('%d/%m/%Y %H:%M:%S')}
    json.dump(R, open(SAL + '.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); os.replace(SAL + '.tmp', SAL); print(json.dumps({k: R[k] for k in list(R)[:9]}, indent=1, ensure_ascii=False) if not EN else 'ENSAYO_OK', round((time.time() - t0)/60, 1), 'min')
