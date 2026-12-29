"""Entrenamiento de la campana micro en dias internos. Receta comun a TODAS las redes: AdamW, lote 512, coseno, EMA 0,995, epocas fijas, gana la EMA final (sin elegir epoca).
Uso: python entrenar_micro.py <red> <semilla> <epocas> [etiqueta] [lr] ; una epoca = 96 pasos = 49 152 ventanas. Todo intento queda en REGISTRO_INTENTOS.md."""
import os, sys, json, time, copy, math, hashlib; sys.path[:0] = ['C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
import numpy as np, torch
import red_micro as RM, tia1s_modelo as TM, entrenar_ctx as C
P, O, L, NP_, HILOS = 'C:/datos_tslif/micro_prep', 'C:/tscmp/out/ext_micro', 512, 96, int(os.environ.get('HILOS', 4)); FIL = os.environ.get('FILAS', 'filas.npz'); log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)


class Datos:
    ne1 = 10                                                                             # canales de 1 s que usa la red: 10 (tesis) o 21 (ampliada)
    def __init__(self, fino=os.environ.get('FINO', 'fino2.npy'), tf=32):
        z = np.load(P + '/' + FIL, allow_pickle=True); self.__dict__.update({k: z[k] for k in z.files}); self.X, self.W, self.tf = np.load(P + '/' + os.environ.get('SEG', 'X21.npy'), mmap_mode='r'), np.load(P + '/' + fino, mmap_mode='r'), tf; self.a, self.b = np.arange(-31, 1)[None], np.arange(-tf + 1, 1)[None]
    def x1(self, f):
        x = np.asarray(self.X[f[:, None] + self.a])[..., :self.ne1]
        if self.ne1 <= 21: return x
        if not hasattr(self, 'V'): self.V = np.load(P + '/lento.npy', mmap_mode='r')                 # tercera escala: 32 pasos de 5 s, pegada como canales 21-34
        i0 = self.dd[f].astype(np.int64)*86_401; g = i0 + (self.kf[f] - self.dd[f].astype(np.int64)*864_001)//10; return np.concatenate([x, self.V[np.maximum(g[:, None] + 5*self.a, i0[:, None])].astype(np.float32)], -1)
    def lote(self, f): return torch.from_numpy(self.x1(f)), torch.from_numpy(self.W[self.kf[f][:, None] + self.b].astype(np.float32)), torch.from_numpy(self.Y[f])


def predecir(red, D, f, claves=('z',)):
    red.eval(); r = {k: [] for k in claves}
    with torch.inference_mode():
        for a in range(0, len(f), 4096):
            x, xf, _ = D.lote(f[a:a + 4096]); o = red(x, xf, audit=True)
            for k in claves:
                if k in o: r[k].append(o[k].numpy())
    return {k: np.concatenate(v) for k, v in r.items() if v}


def anotar(linea):
    """Anade una linea al registro con cerrojo: dos procesos que acaban a la vez no se pisan (paso con p3h)."""
    c = 'C:/tscmp/ext_micro/REGISTRO.lock'
    for _ in range(600):
        try: os.close(os.open(c, os.O_CREAT | os.O_EXCL)); break
        except (FileExistsError, PermissionError): time.sleep(.1)
    with open('C:/tscmp/ext_micro/REGISTRO_INTENTOS.md', 'a', encoding='utf-8') as g: g.write(linea)
    try: os.remove(c)
    except OSError: pass


def bce(z, y): return float(np.mean(np.logaddexp(0, z) - y*z))


if __name__ == '__main__':
    n, sem, E = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); et = sys.argv[4] if len(sys.argv) > 4 else 'p1'; lr = float(sys.argv[5]) if len(sys.argv) > 5 else 2e-3; torch.set_num_threads(HILOS); B = f'{O}/{et}_{n}_s{sem}'
    if os.path.exists(B + '.json'): print('ya hecho'); sys.exit(0)
    D = Datos(); y = D.Y[D.ft]; wp, wn = len(y)/(2*y.sum()), len(y)/(2*(len(y) - y.sum())); torch.manual_seed(sem); red = RM.CATALOGO[n](D.q9); D.ne1 = getattr(red, 'ne1', 10); rng = np.random.default_rng(sem + 11)
    if hasattr(red, 'calibrar2'): red.calibrar2(*D.lote(np.sort(rng.choice(D.ft, 2048, replace=False)))[:2])
    elif hasattr(red, 'calibrar'): red.calibrar(torch.from_numpy(np.asarray(D.X[np.sort(rng.choice(D.ft, 2048, replace=False))])[:, :10]))
    ema = copy.deepcopy(red); par = [(k, p) for k, p in red.named_parameters()]; sin = lambda k, p: p.ndim < 2 or k.startswith(('rpb', 'wq', 'wk')); opt = torch.optim.AdamW([{'params': [p for k, p in par if sin(k, p)], 'weight_decay': 0.}, {'params': [p for k, p in par if not sin(k, p)], 'weight_decay': 1e-2}], lr=lr)
    AUX = np.load(P + '/aux.npy', mmap_mode='r') if n.endswith('+x') else None
    tot, npar, t0, h, k = E*NP_, sum(p.numel() for p in red.parameters()), time.time(), [], 0; log(n, 's', sem, 'parametros', npar, 'pasos', tot, 'lr', lr)
    for ep in range(E):
        red.train(); f = rng.choice(D.ft, NP_*L, replace=False); Ls = 0.; te = time.time()
        for j in range(NP_):
            for g in opt.param_groups: g['lr'] = lr*(min(1, (k + 1)/200)*(.03 + .97*.5*(1 + math.cos(math.pi*k/tot))))
            fb = np.sort(f[j*L:(j + 1)*L]); x, xf, yb = D.lote(fb); opt.zero_grad(); o = red(x, xf, audit=True); l = RM.perdida(o, yb, wn, wp)
            if 'aux' in o: l = l + .1*torch.nn.functional.smooth_l1_loss(o['aux'], torch.from_numpy(AUX[fb].astype(np.float32)))
            if not torch.isfinite(l): log('ABORTA_NAN'); sys.exit(3)
            l.backward(); torch.nn.utils.clip_grad_norm_(red.parameters(), .5); opt.step(); k += 1; Ls += float(l.detach())
            with torch.no_grad():
                d = min(.995, (k + 1)/(k + 10))
                for a, b in zip(ema.parameters(), red.parameters()): a.mul_(d).add_(b, alpha=1 - d)
        if (ep + 1) % 5 == 0 or ep + 1 == E: z = predecir(ema, D, D.fp)['z']; h.append([ep + 1, Ls/NP_, bce(z, D.Y[D.fp]), float(TM.auc(D.Y[D.fp], z))]); log(f'ep {ep+1} loss {Ls/NP_:.4f} bce {h[-1][2]:.5f} auc_parada {h[-1][3]:.5f} | {time.time()-te:.0f} s/ep')
    if FIL != 'filas.npz':                                                               # corte final: aqui NO se mira ninguna AUC de evaluacion; lo hace una sola vez evaluar_final.py
        torch.save(ema.state_dict(), B + '.pt'); json.dump({'red': n, 'semilla': sem, 'epocas': E, 'lr': lr, 'parametros': npar, 'historial_parada': h, 'filas': FIL, 'seg': os.environ.get('SEG', 'X21.npy'), 'fino': os.environ.get('FINO', 'fino2.npy'), 'sha_pesos': hashlib.sha256(open(B + '.pt', 'rb').read()).hexdigest(), 'min': round((time.time() - t0)/60, 1)}, open(B + '.json', 'w'), indent=1); anotar(f"| {time.strftime('%d/%m %H:%M')} | {et} | {n} | {sem} | {E} | {lr} | {npar} | corte final, sin AUC aquí | {(time.time() - t0)/60:.1f} |\n"); log('FIN', n, sem, 'corte final'); sys.exit(0)
    pr = predecir(ema, D, D.fm, ('z', 'z0', 'delta', 'delta_f', 'lambda_f')); ym, dm = D.Y[D.fm], D.dd[D.fm]; auc = float(TM.auc(ym, pr['z'])); dias = {str(D.nom[d]): float(TM.auc(ym[dm == d], pr['z'][dm == d])) for d in np.unique(dm)}
    r = {'red': n, 'semilla': sem, 'epocas': E, 'lr': lr, 'parametros': npar, 'auc_desarrollo': auc, 'bce': bce(pr['z'], ym), 'dias': dias, 'historial': h, 'min': round((time.time() - t0)/60, 1)} | ({'auc_z0': float(TM.auc(ym, pr['z0']))} if 'z0' in pr else {}) | {'std_' + c: float(pr[c].std()) for c in pr}
    torch.save(ema.state_dict(), B + '.pt'); np.save(B + '_z.npy', pr['z'].astype(np.float32)); json.dump(r, open(B + '.json', 'w'), indent=1); anotar(f"| {time.strftime('%d/%m %H:%M')} | {et} | {n} | {sem} | {E} | {lr} | {npar} | {auc:.5f} | {r['min']} |\n"); log('FIN', n, sem, 'AUC desarrollo', round(auc, 5), {k: round(v, 4) for k, v in r.items() if k.startswith(('std', 'auc_z0'))}, r['min'], 'min')
