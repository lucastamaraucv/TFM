"""TS-LIF-CTX en BTC (protocolo 00_protocolo_ctx.md). Mismo panel, cortes, escalado, filas de parada y reglas de parada que R43/R77 (cargador restringido a dias <= 2024-01-13; la prueba no se abre).
Uso: python -B -X utf8 entrenar_ctx.py <CTX|CTX-R|LSTM36-P|LSTM48-EMA> <semilla> [max_epocas_humo]
EMA 0,995 en los cuatro brazos (parada, eleccion y evaluacion con EMA). Perdida BCE ponderada de la ULTIMA posicion; CTX, CTX-R y LSTM36-P suman 0,3 x BCE(z0). LSTM48-EMA conserva la receta historica (WD en todo)."""
import sys, os, json, time, copy, hashlib
sys.path[:0] = ['C:/tscmp/ext_ctx', 'C:/tscmp/ext_r77_pg1', 'C:/tscmp/ext_r53_r54', 'C:/tscmp/ext_r43', 'C:/tscmp/src', 'C:/tscmp/codigo/cloud', 'C:/tscmp/codigo/web_monitor']
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import tia1s_modelo as TM, tialif_2h as T2, comparadores as CP, red_ctx as R
T, HILOS, OUT = 32, 4, 'C:/tscmp/out/ext_ctx'; BRAZOS = ('CTX', 'CTX-R', 'LSTM36-P', 'LSTM48-EMA'); SEMS = [20261022, 20262022, 20263022, 20264022, 20265022]
log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)


class LSTM36P(R.TSLIFCTX):
    """Rival: LSTM de 36 unidades + la MISMA via del presente que CTX (cuantiles, 64, 32, salto). 12 336 parametros."""
    def __init__(self, q):
        nn.Module.__init__(self); self.register_buffer('quantiles', torch.as_tensor(q, dtype=torch.float32).clone())
        self.p1 = nn.Linear(50, 64); self.p2 = nn.Linear(64, 32); self.read_p = nn.Linear(32, 1, bias=False); self.skip = nn.Linear(10, 1)
        for m in self.modules():
            if isinstance(m, nn.Linear): nn.init.xavier_uniform_(m.weight); m.bias is None or nn.init.zeros_(m.bias)
        self.lstm = nn.LSTM(10, 36, batch_first=True); self.salida = nn.Linear(36, 1)

    def forward(self, X, audit=False):
        _, z0 = self.presente(X[:, -1]); d = self.salida(self.lstm(X)[0][:, -1]).squeeze(-1); z = z0 + d
        return {'z': z, 'z0': z0, 'delta': d} if audit else z


def hacer(brazo, q):
    return {'CTX': lambda: R.TSLIFCTX(q), 'CTX-R': lambda: R.TSLIFCTX(q, modo='retardo'), 'LSTM36-P': lambda: LSTM36P(q), 'LSTM48-EMA': lambda: CP.hacer_comparador('LSTM')}[brazo]()


def sin_wd(k, p): return p.ndim < 2 or 'rpb' in k or k.startswith(('wq.', 'wk.'))
def cuantiles(X, f): return np.quantile(X[f].astype(np.float64), [0, .25, .5, .75, 1], axis=0, method='linear').T.astype(np.float32)


def auditar(red, X, fv, y):
    """Descriptivo por epoca: cuanto aporta el pasado sobre la via del presente de la propia red."""
    if not hasattr(red, 'presente'): return {}
    red.eval()
    with torch.no_grad(): o = [red(TM.ventanas(X, fv[a:a + 1024], T), audit=True) for a in range(0, len(fv), 1024)]
    g = lambda k: torch.cat([u[k] for u in o]).numpy(); d = {'auc_z0': TM.auc(y, g('z0')), 'rms_delta': float(np.sqrt((g('delta') ** 2).mean()))}
    return d | ({'std_lambda': float(g('lambda').std()), 'media_lambda': float(g('lambda').mean())} if 'lambda' in o[0] else {})


if __name__ == '__main__':
    import entrenar_r77 as E, sellar_ctx as SE
    brazo, sem = sys.argv[1], int(sys.argv[2]); humo = int(sys.argv[3]) if len(sys.argv) > 3 else 0; assert brazo in BRAZOS and sem in SEMS; torch.set_num_threads(HILOS)
    if not humo and not SE.verificar(): log('ABORTA_SELLO'); sys.exit(4)
    D = OUT + ('_humo' if humo else '') + f'/{brazo}_s{sem}'; os.makedirs(D, exist_ok=True); MIN_EP, PAC, TOPE, MEJ = 24, 10, humo or 80, 1e-4
    if os.path.exists(D + '/FIN.json'): print('ya terminado', D); sys.exit(0)
    P = {**TM.DEFECTO, **json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8'))['parametros']}; L, nv = int(P['lote']), int(P['ventanas']); assert (L, nv) == (128, 24576)
    t0 = time.time(); X, S, nom, cand, dd, tr, va = E.cargar(); f_tr, f_va = (np.flatnonzero(cand & np.isin(dd, x)) for x in (tr, va)); rng0 = np.random.default_rng(int(P['semilla']))
    mu, sd = TM.ajustar_escalado(X, f_tr, rng0); TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True); fv = np.sort(rng0.choice(f_va, int(P['n_val']), replace=False)); ref = 'C:/tscmp/out/todos/A_s20261022'; e0 = np.load(ref + '/escalado.npz')
    if not (np.array_equal(fv, np.load(ref + '/filas_validacion.npy')) and np.allclose(mu, e0['mu'], rtol=1e-6, atol=0) and np.allclose(sd, e0['sd'], rtol=1e-6, atol=0) and (len(f_tr), len(f_va)) == (4035089, 861700)): log('ABORTA_IDENTIDAD'); sys.exit(4)
    q = cuantiles(X, f_tr); fq = 'C:/tscmp/ext_ctx/cuantiles_ctx.npy'
    if not np.array_equal(q, np.load(fq)): log('ABORTA_CUANTILES'); sys.exit(4)
    y = S['Y']; Yt = torch.from_numpy(y); npos = float(y[f_tr].sum()); n = len(f_tr); wn, wp = n / (2 * (n - npos)), n / (2 * npos)
    torch.manual_seed(sem); red = hacer(brazo, q); ema = copy.deepcopy(red); NP = list(red.named_parameters())
    G = [{'params': [p for _, p in NP], 'weight_decay': T2.WD}] if brazo == 'LSTM48-EMA' else [{'params': [p for k, p in NP if sin_wd(k, p)], 'weight_decay': 0.}, {'params': [p for k, p in NP if not sin_wd(k, p)], 'weight_decay': T2.WD}]
    opt = torch.optim.AdamW(G, lr=T2.LR); rng = np.random.default_rng(sem + 11); mejor, est, em, rm, sin, hist, e_ini, motivo = 1e9, None, None, 1e9, 0, [], 0, 'tope'; CK = D + '/ckpt.pt'
    ce = lambda z, t: (-wp * t * F.logsigmoid(z) - wn * (1 - t) * F.logsigmoid(-z)).mean()
    if os.path.exists(CK):
        c = torch.load(CK, map_location='cpu', weights_only=False); red.load_state_dict(c['red']); ema.load_state_dict(c['ema']); opt.load_state_dict(c['opt']); rng.bit_generator.state = c['rng']; mejor, est, em, rm, sin, hist, e_ini = c['e']; log('REANUDA', e_ini)
    log(f'CTX-BTC | {brazo} {sum(p.numel() for p in red.parameters()):,} parametros | s{sem} | hilos {HILOS}')
    if e_ini >= MIN_EP and sin >= PAC: motivo, e_ini = 'paciencia', TOPE
    for ep in range(e_ini, TOPE):
        if os.path.exists(OUT + '/STOP_ALL'): log('DETENIDA_POR_STOP (reanudable)'); sys.exit(6)
        red.train(); te = time.time(); f = rng.choice(f_tr, nv, replace=False); Ls = 0.
        for j in range(0, nv, L):
            qb = f[j:j + L]; xb, yb = TM.ventanas(X, qb, T), Yt[torch.from_numpy(qb)]; opt.zero_grad(); lo = ce(red(xb), yb) if brazo == 'LSTM48-EMA' else R.perdida_ctx(red, xb, yb, wn, wp)
            if not torch.isfinite(lo): log('ABORTA_NAN'); sys.exit(3)
            lo.backward(); torch.nn.utils.clip_grad_norm_(red.parameters(), T2.CLIP); opt.step(); R.actualizar_ema(ema, red); Ls += float(lo.detach()) * len(qb)
        lv, pv = TM.bce_val(ema, X, fv, Yt, T); av = TM.auc(y[fv], pv); aud = auditar(ema, X, fv, y[fv])
        if not np.isfinite(lv): log('ABORTA_NAN bce_val'); sys.exit(3)
        hist.append({'ep': ep + 1, 'loss_tr': Ls / nv, 'bce_val': lv, 'auc_val': av, 's': round(time.time() - te, 1), **aud})
        if lv < mejor: mejor, est, em = lv, {k: v.clone() for k, v in ema.state_dict().items()}, ep + 1
        rm, sin = (lv, 0) if lv < rm - MEJ else (rm, sin + 1)
        torch.save({'red': red.state_dict(), 'ema': ema.state_dict(), 'opt': opt.state_dict(), 'rng': rng.bit_generator.state, 'e': (mejor, est, em, rm, sin, hist, ep + 1)}, CK + '.tmp'); os.replace(CK + '.tmp', CK)
        log(f'ep {ep+1:2d} loss {Ls/nv:.5f} bce {lv:.5f} auc {av:.4f} | mejor {em} | sin {sin} | {time.time()-te:.0f}s |', ' '.join(f'{k} {v:.4f}' for k, v in aud.items()))
        if ep + 1 >= MIN_EP and sin >= PAC: motivo = 'paciencia'; break
    torch.save(est, D + '/pesos.pt'); h = hashlib.sha256(open(D + '/pesos.pt', 'rb').read()).hexdigest()
    json.dump({'brazo': brazo, 'semilla': sem, 'parametros': sum(p.numel() for p in red.parameters()), 'epocas': len(hist), 'mejor_epoca': em, 'bce_val_mejor': mejor, 'auc_val_mejor': hist[em - 1]['auc_val'], 'motivo': motivo, 'historial': hist, 'segundos': round(time.time() - t0, 1), 'hilos': HILOS, 'sha256_pesos': h}, open(D + '/FIN.json', 'w'), indent=1)
    log('FIN', brazo, sem, 'epocas', len(hist), 'mejor', em, 'auc_val', round(hist[em - 1]['auc_val'], 4), motivo)
