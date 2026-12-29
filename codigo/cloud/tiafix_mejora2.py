"""MEJORA de la atencion de TIA-LIF-MS, fase 2 (plans/PREREG_TIALIFMS_MEJORA_PLANTADO.md §5b; revisión r318). Diagnosticos EXPLORATORIOS en D b3
(regla plantada 1, q = 1) y la combinacion de las dos familias que priorizan. No modifica tiafix_atencion.py, tiafix_real.py, tiafix_plantado.py ni
tiafix_mejora.py (los usan procesos en marcha): todo va en este fichero.
- ORA_B (oraculo de enrutamiento, r318): las 10 filas que lee la lectura (T-10..T-1) atienden SOLO a j* (el minuto de mayor |z ofi| entre los
  retardos 10..31 de la ventana; causal: j* <= T-11 < T-10), en todas las cabezas; el resto de la red se entrena con la perdida en la ULTIMA posicion.
  Es un control con informacion privilegiada del generador, no una arquitectura.
- ULT_MAGG: la perdida en la ultima posicion (V-ULT) + magnitud GENERAL log(1 + |x|) de los 16 rasgos (no solo |z ofi|), estandarizada con el
  entrenamiento, en MS y en MS_SIN. Combina las dos familias del cribado (protocolo y representacion) sin columna a medida de la regla.
- sondas: en los puntos de control congelados, ¿se recupera el ganador j* (entre 22) con un sondeo lineal desde la entrada, la entrada + |x|, la
  salida LayerNorm del codificador, la tasa de impulsos s0 y la clave K (potencial de membrana medio)? Entrena en el bloque 2 y evalua en el 3.
- ULT con mas epocas: V-ULT y V-MAG (MS) mejoraban aun en la epoca 8 (el tope); 'ULT' con epocas > 8 mide cuanto se pierde por el tope.
- diag: intervencion de 1, 10 y 32 filas y argmax frente a m* en los puntos de control de V-ULT y V-MAG (r318).
Uso: python tiafix_mejora2.py control | humo | sondas | diag <V-ULT|V-MAG|fichero.npz> | entrenar <ULT|ORA_B|ULT_MAGG> <semilla> <MS|MS_SIN> <epocas>"""
import json, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI); sys.path.insert(0, os.path.join(AQUI, '..'))
import tialif_2h as T2                                                                            # importa recursos antes que numpy
from rutas import RAIZ                                                                    # raíz del repo (antes 'E:/TS-LIF' fijo del servidor; PC nueva 2026-10-20)
import h1min_tia as HT
import tiafix_real as TR
import tiafix_plantado as PL
import tiafix_mejora as MJ
import tiafix_atencion as TA
import tialif_variantes as TV
import numpy as np, torch

DIRM2 = RAIZ + '/logs_cloud/tiafix/mejora2'; KLEE = T2.KR; _ORA = {'obj': None}; _VENT = HT.ventanas_min


def j_estrella(G, idx):
    """Posicion en la ventana (0..21) del minuto de mayor |G[:, 9]| entre los retardos 10..31 (la de tiafix_plantado.etiqueta_z)."""
    idx = np.asarray(idx); off = np.arange(-PL.LAG_MAX, -PL.LAG_MIN + 1)
    return np.abs(G[idx[:, None] + off[None], PL.CLAVE]).argmax(1)


def ventanas_con_obj(G, idx, T=HT.T_MIN):
    _ORA['obj'] = torch.as_tensor(j_estrella(G, idx)); return _VENT(G, idx, T)


class AtencionOraculoB(TA.AtencionFix):
    """Copia EXACTA de AtencionFix.forward para la configuracion F2 (sim membrana, pesos softmax) con, opcionalmente, las KLEE ultimas filas fijadas en
    one-hot en j* (oraculo B). Con oraculo=False es identica bit a bit a AtencionFix (se comprueba en `control`)."""
    oraculo, escala = True, 1.0                                                               # escala: multiplica score/tau (solo diagnostico; 1.0 = F2)

    def forward(self, s, diag=None):
        cfg = self.cfg; B, T, D, Ts = s.shape; H, dk = self.H, self.dk
        assert cfg['sim'] == 'membrana' and cfg['pesos'] == 'softmax' and getattr(self, 'qk_entrada', None) is None
        cv = torch.tril(torch.ones(T, T, dtype=s.dtype))[None, None]
        proy = lambda capas, z: torch.stack([T2.lineal_t(l, z) for l in capas], 1)
        c_q, c_k, c_v = proy(self.w_q, s), proy(self.w_k, s), proy(self.w_v, s)
        q_sd, q_ss, _, q_vd, q_vs = TV.tslif_v(self.ts_q, c_q); k_sd, k_ss, _, k_vd, k_vs = TV.tslif_v(self.ts_k, c_k); v_sd, v_ss, _ = self.ts_v(c_v)
        om = torch.sigmoid(self.p_omega)[None, :, None, None]
        sim = (om * torch.einsum('bhik,bhjk->bhij', q_vd.mean(-1), k_vd.mean(-1)) + (1 - om) * torch.einsum('bhik,bhjk->bhij', q_vs.mean(-1), k_vs.mean(-1))) / dk ** 0.5
        idx = torch.arange(T); rel = (idx[:, None] - idx[None, :]).clamp(-self.R, self.R) + self.R
        score = sim + self.rpb[:, rel][None] + torch.where(cv > 0, 0.0, -1e9)
        b4 = lambda v: v[None, :, None, None]
        tau = b4(torch.nn.functional.softplus(self.p_tau) + 0.05); a = torch.softmax(score / tau if self.escala == 1.0 else score / tau * self.escala, -1) * cv
        if self.oraculo:
            obj = _ORA['obj']; assert obj is not None and len(obj) == B and int(obj.max()) < T - KLEE, 'oraculo sin j* o no causal'
            a = a.clone(); a[:, :, T - KLEE:, :] = 0.0
            a[torch.arange(B)[:, None, None], torch.arange(H)[None, :, None], torch.arange(T - KLEE, T)[None, None, :], obj[:, None, None]] = 1.0
        if getattr(self, 'intervencion', None) is not None:
            a = a.clone()
            for i in range(T - getattr(self, 'filas_intervenidas', 1), T):
                fila, n = a[:, :, i, :i + 1], i + 1
                if self.intervencion == 'uniforme': a[:, :, i, :n] = 1.0 / n
                else:
                    g = torch.Generator().manual_seed(12345 + T - 1 - i); perm = torch.stack([torch.randperm(n, generator=g) for _ in range(B)])
                    a[:, :, i, :n] = torch.gather(fila, 2, perm[:, None, :].expand(B, H, n))
        if self.guardar: self.a_guardada = a.detach()
        ko = torch.sigmoid(self.p_kappa_out)[None, :, None, None, None]
        c_out = ko * torch.einsum('bhij,bhjkt->bhikt', a, v_sd) + (1 - ko) * torch.einsum('bhij,bhjkt->bhikt', a, v_ss)
        _, _, o_h = self.ts_out(c_out); multi = o_h.permute(0, 2, 1, 3, 4).reshape(B, T, H * dk, Ts)
        c_o = T2.lineal_t(self.w_o, multi); _, _, o = self.ts_o(c_o)
        if diag is not None:
            for nom, x in (('q_sd', q_sd), ('q_ss', q_ss), ('k_sd', k_sd), ('k_ss', k_ss), ('v_sd', v_sd), ('v_ss', v_ss), ('att_out_h', o_h), ('wo', o)): diag.setdefault(nom, []).append(float(x.mean()))
            diag.setdefault('att_max_fila', []).append(float(a.max(-1).values.mean()))
        return o, [c_q, c_k, c_v, c_out, c_o], [self.ts_q.schur(), self.ts_k.schur(), self.ts_v.schur(), self.ts_out.schur(), self.ts_o.schur(), self.schur_att()[0]]


def con_magnitud_general(datos):
    def d(conjunto, cual, bb):
        G, Y, M, pos, bloque, y = datos(conjunto, cual, bb); tr = pos[bloque < bb]; A = np.log1p(np.abs(G.astype(np.float64)))
        A = (A - A[tr].mean(0)) / (A[tr].std(0) + 1e-12); return np.hstack([G, A.astype(G.dtype)]), Y, M, pos, bloque, y
    return d


def fichero2(variante, epocas, brazo, semilla, d=DIRM2): return os.path.join(d, f'mj2_{variante}_e{epocas}_r1_q1_{brazo}_{semilla}.npz')


def entrenar(variante, semilla, brazo, epocas, d=DIRM2):
    """epocas = tope de epocas (8 = el protocolo; la paciencia 3 y la parada por la BCE de validacion de la ultima posicion no cambian). En el
    cribado, V-ULT y V-MAG (MS) seguian mejorando en la epoca 8: el tope, no la paciencia, termino el entrenamiento."""
    os.makedirs(d, exist_ok=True); fin = fichero2(variante, epocas, brazo, semilla, d); tmp = fin[:-4] + '_tmp.npz'
    if os.path.exists(fin): print('ya existe', fin, flush=True); return
    HT.datos = MJ.datos_regla(1, 1.0); HT.perdida_mascara = MJ.solo_ultima                    # todas las variantes usan la perdida en la ultima posicion
    if variante == 'ULT_MAGG': HT.datos = con_magnitud_general(HT.datos)
    elif variante == 'ORA_B':
        assert brazo == 'MS', 'el oraculo solo tiene sentido con atencion'; HT.ventanas_min = ventanas_con_obj; TA.AtencionFix = AtencionOraculoB
    elif variante != 'ULT': raise ValueError(variante)
    HT.MAX_EP_MIN = epocas; print('MEJORA2', variante, 'epocas', epocas, 'semilla', semilla, brazo, flush=True)
    TR.entrenar(PL.CONJ, PL.BB, semilla, brazo, tmp)
    os.replace(tmp[:-4] + '_pesos.pt', fin[:-4] + '_pesos.pt'); os.replace(tmp, fin); print('FIN_MEJORA2', os.path.basename(fin), flush=True)


def humo():
    """1 epoca minima (carpeta aparte) de los dos caminos nuevos: ORA_B MS (oraculo dentro del entrenamiento y de la evaluacion) y ULT_MAGG MS_SIN."""
    HT.VENTANAS, HT.N_VAL, HT.N_CL = 640, 256, 512
    entrenar('ORA_B', 20261101, 'MS', 1, d=os.path.join(DIRM2, 'humo')); entrenar('ULT_MAGG', 20261101, 'MS_SIN', 1, d=os.path.join(DIRM2, 'humo'))
    print('HUMO_MEJORA2_OK', flush=True)


def control():
    """AtencionOraculoB con oraculo=False == AtencionFix (F2) bit a bit (normal y con intervencion de 10 filas); con oraculo=True, las 10 filas leidas
    son one-hot en j* y las demas no cambian."""
    torch.manual_seed(0); B, T, D, Ts = 6, HT.T_MIN, T2.DM, T2.TS; s = (torch.rand(B, T, D, Ts) < 0.3).float()
    a0 = TA.AtencionFix(TA.CFG['F2'], T=T); a1 = AtencionOraculoB(TA.CFG['F2'], T=T); a1.load_state_dict(a0.state_dict())
    for m in (a0, a1): m.guardar = True
    a1.oraculo = False
    with torch.no_grad():
        for iv in (None, 'uniforme', 'permutada'):
            for m in (a0, a1): m.intervencion = iv; m.filas_intervenidas = KLEE
            o0, o1 = a0(s)[0], a1(s)[0]; assert torch.equal(o0, o1) and torch.equal(a0.a_guardada, a1.a_guardada), f'oraculo apagado != F2 ({iv})'
        for m in (a0, a1): m.intervencion = None
        a1.oraculo = True; _ORA['obj'] = torch.as_tensor(np.random.default_rng(1).integers(0, T - KLEE, B)); _ = a0(s)[0], a1(s)[0]; A1 = a1.a_guardada; A0 = a0.a_guardada
        obj = _ORA['obj']
        assert torch.allclose(A1[:, :, T - KLEE:, :].sum(-1), torch.ones(B, a1.H, KLEE))
        assert all(float(A1[b, h, i, obj[b]]) == 1.0 for b in range(B) for h in range(a1.H) for i in range(T - KLEE, T))
        assert torch.equal(A1[:, :, :T - KLEE, :], A0[:, :, :T - KLEE, :]), 'el oraculo toca filas no leidas'
    G = np.random.default_rng(2).standard_normal((5000, 16)); idx = np.arange(100, 140)
    js = j_estrella(G, idx); z = PL.etiqueta_z(G, idx); assert np.array_equal((G[idx - PL.LAG_MAX + js, PL.VALOR] > 0).astype(int), z), 'j* no reproduce Z'
    G2 = con_magnitud_general(lambda c, q, b: (G[:, :16].astype(np.float32), None, None, np.arange(64, 5000), np.r_[np.zeros(3000, int), np.ones(1936, int) * 3], None))('D', 'F1', 3)[0]
    assert G2.shape[1] == 32 and np.allclose(G2[:, :16], G[:, :16].astype(np.float32))
    print('CONTROL_MEJORA2_OK: oraculo apagado = F2 bit a bit (normal, uniforme, permutada); oraculo encendido = one-hot en j* solo en las 10 filas leidas; j* reproduce Z; magnitud general 16 -> 32', flush=True)


def diag(nom):
    """revisión r318: intervencion de las k = 1, 10 y 32 ultimas filas (uniforme y permutada) y argmax de la ultima fila frente a m*, en un punto de control
    del cribado (V-ULT, V-MAG) o de esta fase; misma logica que tiafix_plantado_diag.main. k = 1 debe reproducir las AUC de FIN_MS (comprobacion)."""
    from h1min_ga import auc
    T2.TP.recursos.limitar(); torch.set_num_threads(1)
    f = {'V-ULT': MJ.fichero('ULT', 1, 1.0, MJ.SEM_CRIBADO, 'MS'), 'V-MAG': MJ.fichero('MAG', 1, 1.0, MJ.SEM_CRIBADO, 'MS')}.get(nom, nom)
    datos = MJ.datos_regla(1, 1.0)
    if nom == 'V-MAG': datos = MJ.con_magnitud(datos)
    elif 'ULT_MAGG' in os.path.basename(f): datos = con_magnitud_general(datos)
    G, Y, M, pos, bloque, yp = datos(PL.CONJ, PL.CUAL, PL.BB); evf = np.flatnonzero(bloque == PL.BB); ev = pos[evf]; yp = yp[evf]
    lag_star = PL.LAG_MAX - j_estrella(G, ev); sub = np.sort(np.random.default_rng(20261977).choice(len(ev), 5000, replace=False))
    red = TR.hacer_red('MS', G.shape[1]); red.load_state_dict(torch.load(f[:-4] + '_pesos.pt')); red.eval(); at = red.attn; Z = np.load(f)
    pred = lambda idx: torch.cat([torch.sigmoid(red(_VENT(G, idx[j:j + 256]))) for j in range(0, len(idx), 256)]).numpy(); r = {'punto': os.path.basename(f)}
    with torch.no_grad():
        pe = pred(ev); r['dif_max_con_pe_guardada'] = float(np.abs(pe - Z['pe']).max()); r['auc_normal'] = auc(yp, pe)
        for k in (1, 10, 32):
            at.filas_intervenidas = k
            for iv in ('uniforme', 'permutada'): at.intervencion = iv; r[f'auc_k{k}_{iv}'] = auc(yp, pred(ev))
            at.intervencion = None
        for iv in ('uniforme', 'permutada'): r[f'dif_k1_{iv}_con_FIN_MS'] = float(np.abs(r[f'auc_k1_{iv}'] - auc(yp, Z[f'pe_{iv}'])))
        r['tau_por_cabeza'] = (torch.nn.functional.softplus(at.p_tau) + 0.05).tolist()               # Barnfield (prueba propia): direccion aprendida, escala diminuta
        ob = AtencionOraculoB(TA.CFG['F2'], T=HT.T_MIN); ob.load_state_dict(at.state_dict()); ob.oraculo = False; red.attn = ob
        r['dif_max_clase_oraculo_apagado'] = float(np.abs(pred(ev) - pe).max())                       # debe ser 0: la copia del forward es exacta
        for c in (0.5, 2.0, 4.0): ob.escala = c; r[f'auc_temperatura_x{c:g}'] = auc(yp, pred(ev))
        ob.escala = 1.0; red.attn = at
        at.filas_intervenidas = 1; A = []; at.guardar = True
        for j in range(0, len(sub), 256): red.forward(_VENT(G, ev[sub[j:j + 256]])); A.append(at.a_guardada[:, :, -1, :].clone())
        at.guardar = False
    A = torch.cat(A).numpy(); T = A.shape[-1]; ps = T - 1 - lag_star[sub]; n = np.arange(len(sub)); masa = A[n, :, ps]; amax = A.argmax(-1)
    r['por_cabeza'] = [{'frac_argmax_en_mstar': float((amax[:, h] == ps).mean()), 'masa_media_en_mstar': float(masa[:, h].mean()),
                        'masa_zona_10_31': float(A[:, h, T - 1 - PL.LAG_MAX:T - PL.LAG_MIN].sum(-1).mean())} for h in range(A.shape[1])]
    os.makedirs(DIRM2, exist_ok=True); fo = os.path.join(DIRM2, 'DIAG_' + os.path.basename(f)[:-4] + '.json'); json.dump(r, open(fo + '.tmp', 'w'), indent=1); os.replace(fo + '.tmp', fo)
    print('DIAG_MEJORA2', json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != 'por_cabeza'}), flush=True)
    print('DIAG_CABEZAS', json.dumps(r['por_cabeza']), flush=True)


def representaciones(red, xb):
    """Representaciones por posicion: salida LayerNorm del codificador c0 [B,T,DM], tasa de impulsos s0 [B,T,DM] y clave K = media del potencial
    de membrana de ts_k, concatenada por cabezas [B,T,H*dk]. Mismo calculo que RedTIAFix.todo / AtencionFix.forward (sin entrenar)."""
    B, T, C = xb.shape; s_in = torch.cat([torch.sigmoid(xb), torch.sigmoid(-xb)], -1)
    c0 = red.in_proj(s_in) + red.pe_scale * red.pos_enc[None, :T]; c0 = red.ln_enc(c0) if red.ln_enc is not None else c0
    c_e = c0[..., None].expand(B, T, T2.DM, T2.TS); _, _, s0 = red.ts_embed(c_e); at = red.attn
    c_k = torch.stack([T2.lineal_t(l, s0) for l in at.w_k], 1); k_vd = TV.tslif_v(at.ts_k, c_k)[3]
    return {'enc_ln': c0, 's0_tasa': s0.mean(-1), 'K_membrana': k_vd.mean(-1).permute(0, 2, 1, 3).reshape(B, T, -1)}


def sondas(n=5000, pasos=400):
    """Recuperacion de j* (22 clases, softmax sobre las posiciones candidatas de una puntuacion lineal compartida) desde cada representacion."""
    T2.TP.recursos.limitar(); torch.set_num_threads(1); torch.manual_seed(0); res = {}
    G, Y, M, pos, bloque, y = PL._DATOS(PL.CONJ, PL.CUAL, PL.BB); rng = np.random.default_rng(20261977)
    ix = {b: np.sort(rng.choice(pos[bloque == b], n, replace=False)) for b in (2, 3)}; js = {b: torch.as_tensor(j_estrella(G, ix[b])) for b in (2, 3)}
    puntos = {'base_q1_' + str(s): PL.fichero_red(1.0, s, 'MS')[:-4] + '_pesos.pt' for s in PL.SEMILLAS}
    puntos.update({'V-ULT': MJ.fichero('ULT', 1, 1.0, MJ.SEM_CRIBADO, 'MS')[:-4] + '_pesos.pt', 'V-MAG': MJ.fichero('MAG', 1, 1.0, MJ.SEM_CRIBADO, 'MS')[:-4] + '_pesos.pt'})
    def sonda(Rtr, Rte, jtr, jte):
        cand = slice(0, PL.LAG_MAX - PL.LAG_MIN + 1); mu, sd = Rtr.mean((0, 1)), Rtr.std((0, 1)) + 1e-6; Rtr, Rte = (Rtr - mu) / sd, (Rte - mu) / sd
        w = torch.zeros(Rtr.shape[-1], requires_grad=True); opt = torch.optim.Adam([w], lr=0.05)
        for _ in range(pasos):
            opt.zero_grad(); loss = torch.nn.functional.cross_entropy(Rtr[:, cand] @ w, jtr); loss.backward(); opt.step()
        with torch.no_grad(): return float(((Rte[:, cand] @ w).argmax(1) == jte).float().mean())
    for nom, f in puntos.items():
        if not os.path.exists(f): res[nom] = 'SIN PUNTO DE CONTROL'; continue
        Gx = G if nom != 'V-MAG' else MJ.con_magnitud(lambda c, q, b: (G, Y, M, pos, bloque, y))('D', 'F1', 3)[0]
        red = TR.hacer_red('MS', Gx.shape[1]); red.load_state_dict(torch.load(f)); red.eval(); R = {}
        with torch.no_grad():
            for b in (2, 3):
                X = torch.cat([_VENT(Gx, ix[b][j:j + 500]) for j in range(0, n, 500)]); rep = {'entrada': X, 'entrada_mas_abs': torch.cat([X, X.abs()], -1)}
                rep.update({k: torch.cat([representaciones(red, X[j:j + 250])[k] for j in range(0, n, 250)]) for k in ('enc_ln', 's0_tasa', 'K_membrana')}); R[b] = rep
        res[nom] = {k: sonda(R[2][k], R[3][k], js[2], js[3]) for k in R[2]}; T2.TP.recursos.vigilar(f'sondas {nom}')
        print('SONDA', nom, json.dumps({k: round(v, 3) for k, v in res[nom].items()}), flush=True)
    res['azar'] = 1 / 22; os.makedirs(DIRM2, exist_ok=True); json.dump(res, open(os.path.join(DIRM2, 'SONDAS_GANADOR.json'), 'w'), indent=1); print('FIN_SONDAS', flush=True)


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'control': control()
    elif a == 'sondas': sondas()
    elif a == 'entrenar': entrenar(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
    elif a == 'humo': humo()
    elif a == 'diag': diag(sys.argv[2])
    else: raise ValueError(a)
