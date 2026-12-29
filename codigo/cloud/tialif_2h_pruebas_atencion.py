"""Pruebas OBJETIVAS del mecanismo de atencion de TIA-LIF (AtencionTIA de tialif_2h.py, la que corre en ETH), pedidas por el usuario (2026-10-13):
«analiza si el mecanismo de atencion de TIA-LIF esta bien implementado, usa pruebas». NO modifica tialif_2h.py (congelado para ETH).
Criterios fijados ANTES de ejecutar (plans/PRUEBAS_ATENCION_TIALIF.md):
  P1 fidelidad: con los MISMOS parametros, AtencionTIA == MultiHeadTIAAttention de tia_lif_sinfuga.py (float64): fraccion de espigas de salida distintas <= 1e-4,
     en el inicio y con parametros perturbados; ademas, los valores iniciales de los escalares coinciden.
  P2 causalidad: alterar s en posiciones > t0 no cambia la salida en <= t0 (dif exacta 0) y los pesos a[i, j > i] son exactamente 0.
  P3 normalizacion: filas activas suman 1 (|dif| <= 1e-6), pesos >= 0.
  P4 el ganador-se-lo-lleva elige lo mas parecido: la posicion de mayor score recibe el peso maximo de su fila en >= 99 % de las filas.
  P5 gradientes: finitos y no nulos en w_q, w_k, w_v, rpb, p_omega, delta_d, w_o.
  P6 recuperacion POSICIONAL (tarea sintetica: y_t = signo de x_{t-16}; 16 > K = 10 de la lectura, sin otra via): atencion FUNCIONAL si la red completa
     acierta >= 0,90 en la ultima posicion Y la red sin atencion <= 0,60; concentracion: en la mejor cabeza, peso medio en t-16 >= 0,5.
  P7 recuperacion por CONTENIDO (memoria asociativa: 8 pares clave-valor en posiciones aleatorias 0..20; en la ultima posicion, la clave consultada;
     y = su valor): FUNCIONAL si la red completa >= 0,80 Y sin atencion <= 0,60; concentracion en la posicion de la clave consultada (descriptiva).
  Validez de P6/P7: un control con atencion softmax estandar (1 capa, mismas entradas y presupuesto) debe acertar >= 0,90; si no, la tarea o el
  presupuesto no son validos y la prueba es NO CONCLUYENTE.
Uso: python tialif_2h_pruebas_atencion.py <dir_ref_tialif> <salida> [pasos=800]
     <dir_ref_tialif> = carpeta con tia_lif_sinfuga.py y training_logger.py de origin/experiment/tialif-sinfuga-v1:tialif/"""
import json, os, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import tialif_2h as T2                                                                        # importa recursos antes que numpy
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

SEM, BATCH, LR, CLIP = 20261209, 32, 2e-3, 0.5
TT, K_POS, N_EVAL = 32, 16, 2000
TS_N = ('p_alpha1', 'p_alpha2', 'beta2', 'p_gamma1', 'p_gamma2', 'p_vth', 'p_vth_d', 'p_kappa')
ATT_N = ('p_omega', 'p_alpha1_att', 'p_alpha2_att', 'beta1_att', 'beta2_att', 'p_gamma1_att', 'p_gamma2_att', 'p_vth_att', 'p_kappa_att', 'delta_d', 'delta_s', 'p_kappa_out')


# ---------- copia exacta del camino de pesos de AtencionTIA.forward (lineas 107-126) para poder inspeccionar a; se verifica que reproduce la salida ----------
def pesos(att, s):
    B, T, D, Ts = s.shape; H, dk = att.H, att.dk
    cv = torch.tril(torch.ones(T, T, dtype=s.dtype))[None, None]
    proy = lambda capas: torch.stack([T2.lineal_t(l, s) for l in capas], 1)
    c_q, c_k, c_v = proy(att.w_q), proy(att.w_k), proy(att.w_v)
    q_sd, q_ss, _ = att.ts_q(c_q); k_sd, k_ss, _ = att.ts_k(c_k); v_sd, v_ss, _ = att.ts_v(c_v)
    om = torch.sigmoid(att.p_omega)[None, :, None, None]
    sim = om * torch.einsum('bhikt,bhjkt->bhij', q_sd, k_sd) + (1 - om) * torch.einsum('bhikt,bhjkt->bhij', q_ss, k_ss)
    idx = torch.arange(T); rel = (idx[:, None] - idx[None, :]).clamp(-att.R, att.R) + att.R
    score = sim / (dk * Ts) + att.rpb[:, rel][None] + torch.where(cv > 0, 0.0, -1e9)
    b4 = lambda v: v[None, :, None, None]
    a1, a2, b1, b2 = b4(torch.sigmoid(att.p_alpha1_att.clamp(max=0.0))), b4(torch.sigmoid(att.p_alpha2_att)), b4(att.beta1_att), b4(att.beta2_att)
    g1, g2, vt, ka = b4(F.softplus(att.p_gamma1_att)), b4(F.softplus(att.p_gamma2_att)), b4(F.softplus(att.p_vth_att) + 1e-3), b4(torch.sigmoid(att.p_kappa_att))
    dd, ds = b4(att.delta_d.clamp(1e-4, 0.010)), b4(att.delta_s.clamp(1e-4, 0.010))
    ud = us = sd = ss = acc = torch.zeros_like(score)
    for _ in range(att.A):
        ud = a1 * ud + b1 * us + (1 - a1) * score - g1 * vt * sd; tau_d = (T2.MaxLSE.apply(ud) - dd).clamp(max=1.5); sd = T2.Escalon.apply(ud - tau_d) * cv
        us = a2 * us + b2 * ud + (1 - a2) * score - g2 * vt * ss; tau_s = (T2.MaxLSE.apply(us) - ds).clamp(max=1.5); ss = T2.Escalon.apply(us - tau_s) * cv
        acc = acc + ka * sd + (1 - ka) * ss; ud = ud - g1 * vt * sd; us = us - g2 * vt * ss
    acc = acc * cv; a = (acc / acc.sum(-1, keepdim=True).clamp(min=1e-8)).clamp(0.0, T2.CMAX)
    return a, acc, score, (v_sd, v_ss)


def salida(att, a, v):
    B, H, T = a.shape[:3]; v_sd, v_ss = v; ko = torch.sigmoid(att.p_kappa_out)[None, :, None, None, None]
    c_out = ko * torch.einsum('bhij,bhjkt->bhikt', a, v_sd) + (1 - ko) * torch.einsum('bhij,bhjkt->bhikt', a, v_ss)
    _, _, o_h = att.ts_out(c_out); multi = o_h.permute(0, 2, 1, 3, 4).reshape(B, T, H * att.dk, -1)
    _, _, o = att.ts_o(T2.lineal_t(att.w_o, multi)); return o


def espigas(B, T, D=T2.DM, Ts=T2.TS, p=0.3, semilla=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(semilla); return (torch.rand(B, T, D, Ts, generator=g) < p).to(dtype)


# ---------- P1 fidelidad ----------
def copiar(ref, att):
    with torch.no_grad():
        for h, hd in enumerate(ref.heads):
            for a, b in ((att.w_q[h], hd.w_q), (att.w_k[h], hd.w_k), (att.w_v[h], hd.w_v)): a.weight.copy_(b.weight); a.bias.copy_(b.bias)
            for m, t in ((att.ts_q, hd.ts_q), (att.ts_k, hd.ts_k), (att.ts_v, hd.ts_v), (att.ts_out, hd.ts_out)):
                assert float(t.beta1) == 0.0
                for n in TS_N: getattr(m, n)[h] = getattr(t, n)
            att.rpb[h] = hd.rpb
            for n in ATT_N: getattr(att, n)[h] = getattr(hd, n)
        att.w_o.weight.copy_(ref.w_o.weight); att.w_o.bias.copy_(ref.w_o.bias)
        for n in TS_N: getattr(att.ts_o, n)[0] = getattr(ref.ts_o, n)


def p1_fidelidad(dir_ref):
    sys.path.insert(0, dir_ref); import tia_lif_sinfuga as M
    torch.manual_seed(SEM); ref = M.MultiHeadTIAAttention(T2.DM, T2.NH, T2.TS, T2.ATT, c_max=T2.CMAX, seq_len=TT).double()
    att = T2.AtencionTIA(T=TT).double()
    dif_ini = []                                                                               # valores iniciales de los escalares (no aleatorios)
    for h, hd in enumerate(ref.heads):
        for nm, m, t in (('q', att.ts_q, hd.ts_q), ('k', att.ts_k, hd.ts_k), ('v', att.ts_v, hd.ts_v), ('out', att.ts_out, hd.ts_out)):
            dif_ini += [f'{nm}.{n}[{h}]' for n in TS_N if abs(float(getattr(m, n)[h]) - float(getattr(t, n))) > 1e-12]
        dif_ini += [f'{n}[{h}]' for n in ATT_N if abs(float(getattr(att, n)[h]) - float(getattr(hd, n))) > 1e-12]
        dif_ini += [f'rpb[{h}]'] if float((att.rpb[h] - hd.rpb).abs().max()) > 0 else []
    dif_ini += [f'ts_o.{n}' for n in TS_N if abs(float(getattr(att.ts_o, n)[0]) - float(getattr(ref.ts_o, n))) > 1e-12]
    res = {'escalares_iniciales_distintos': dif_ini}
    for caso in ('inicio', 'perturbado'):
        if caso == 'perturbado':
            g = torch.Generator().manual_seed(SEM + 1)
            with torch.no_grad():
                for hd in ref.heads:
                    for t in (hd.ts_q, hd.ts_k, hd.ts_v, hd.ts_out):
                        for n in TS_N: getattr(t, n).add_(0.3 * torch.randn((), generator=g, dtype=torch.float64))
                        t.beta2.clamp_(-2.0, 0.5)                                              # el camino vectorizado del original no recorta beta2: se compara dentro del rango
                    for n in ATT_N: getattr(hd, n).add_(0.3 * torch.randn((), generator=g, dtype=torch.float64))
                    hd.p_alpha1_att.clamp_(max=0.0); hd.delta_d.clamp_(1e-4, 0.010); hd.delta_s.clamp_(1e-4, 0.010)   # diferencia declarada r170 fuera de juego
                    hd.rpb.add_(0.2 * torch.randn(hd.rpb.shape, generator=g, dtype=torch.float64))
                for n in TS_N: getattr(ref.ts_o, n).add_(0.3 * torch.randn((), generator=g, dtype=torch.float64))
                ref.ts_o.beta2.clamp_(-2.0, 0.5)
        copiar(ref, att); s = espigas(4, TT, semilla=SEM + 2, dtype=torch.float64)
        with torch.no_grad(): o_ref = ref(s)['seq']; o = att(s)[0]
        res[caso] = {'frac_espigas_distintas': float((o_ref != o).double().mean()), 'max_dif': float((o_ref - o).abs().max()), 'tasa_salida': float(o.mean())}
    res['PASA'] = (not dif_ini) and all(res[c]['frac_espigas_distintas'] <= 1e-4 for c in ('inicio', 'perturbado'))
    return res


# ---------- P2..P5 con la atencion del experimento (parametros iniciales y perturbados) ----------
def p2_p5():
    res = {}
    for caso in ('inicio', 'perturbado'):
        torch.manual_seed(SEM + 3); att = T2.AtencionTIA(T=TT)
        if caso == 'perturbado':
            with torch.no_grad():
                for n, p in att.named_parameters():
                    if p.dim() <= 1 and 'w_' not in n: p.add_(0.3 * torch.randn_like(p))
                att.rpb.add_(0.2 * torch.randn_like(att.rpb))
                for d in (att.delta_d, att.delta_s): d.uniform_(0.002, 0.009)                       # dentro del recorte [1e-4; 0,010] (fuera de el no hay gradiente)
        s = espigas(8, TT, semilla=SEM + 4)
        with torch.no_grad():
            a, acc, score, v = pesos(att, s); o = att(s)[0]
            reproduce = bool(torch.equal(salida(att, a, v), o))
            peor = 0.0
            for t0 in (3, 10, 20, TT - 2):
                s2 = s.clone(); s2[:, t0 + 1:] = espigas(8, TT - t0 - 1, semilla=SEM + 5 + t0)
                peor = max(peor, float((att(s2)[0][:, :t0 + 1] - o[:, :t0 + 1]).abs().max()))
            fut = float(a.masked_select(torch.triu(torch.ones(TT, TT, dtype=torch.bool), 1)[None, None].expand_as(a)).abs().max())
            act = acc.sum(-1) > 0; filas = a.sum(-1)
            dev = float((filas - 1).abs()[act].max()) if act.any() else float('nan')
            sc = score.masked_fill(torch.triu(torch.ones(TT, TT, dtype=torch.bool), 1)[None, None], -float('inf'))
            jstar = sc.argmax(-1, keepdim=True); w_star = a.gather(-1, jstar)[..., 0]; amax = a.max(-1).values
            elige_max = float(((w_star >= amax - 1e-7) & act).float().sum() / act.float().sum())
            n_i = torch.arange(1, TT + 1, dtype=torch.float32)[None, None, :]
            res[caso] = {'salida_reproducida_por_la_copia': reproduce, 'P2_max_cambio_pasado': peor, 'P2_max_peso_futuro': fut,
                         'P3_filas_activas': float(act.float().mean()), 'P3_max_dev_suma': dev, 'P3_min_peso': float(a.min()),
                         'P4_ganador_es_el_mas_parecido': elige_max, 'peso_max_medio_fila': float(amax.mean()), 'peso_max_si_uniforme': float((1 / n_i).mean()),
                         'frac_posiciones_con_peso_por_fila': float(((a > 0).float().sum(-1) / n_i).mean()),
                         'scores_distintos_por_fila_medio': float(np.mean([len(torch.unique(score[0, 0, i, :i + 1])) for i in range(TT)]))}
        att.zero_grad(); o = att(s)[0]; (o * torch.randn_like(o)).sum().backward()
        gr = {n: float(getattr(att, n).grad.abs().sum()) if not isinstance(getattr(att, n), nn.ModuleList) else float(sum(l.weight.grad.abs().sum() for l in getattr(att, n)))
              for n in ('w_q', 'w_k', 'w_v', 'rpb', 'p_omega', 'delta_d')}
        gr['w_o'] = float(att.w_o.weight.grad.abs().sum()); res[caso]['P5_gradientes'] = gr
    ok = lambda r: (r['salida_reproducida_por_la_copia'] and r['P2_max_cambio_pasado'] == 0.0 and r['P2_max_peso_futuro'] == 0.0 and r['P3_max_dev_suma'] <= 1e-6
                    and r['P3_min_peso'] >= 0.0 and r['P4_ganador_es_el_mas_parecido'] >= 0.99 and all(np.isfinite(v) and v > 0 for v in r['P5_gradientes'].values()))
    res['PASA_P2_P5'] = all(ok(res[c]) for c in ('inicio', 'perturbado'))
    return res


# ---------- P6 / P7: tareas sinteticas ----------
def gen_posicional(rng, B):
    x = np.zeros((B, TT, 4), np.float32); x[:, :, 0] = rng.choice([-1.0, 1.0], (B, TT)); x[:, :, 1:] = rng.normal(0, 1, (B, TT, 3))
    y = np.full((B, TT), np.nan, np.float32); y[:, K_POS:] = (x[:, :-K_POS, 0] > 0); obj = np.full(B, TT - 1 - K_POS)
    return torch.from_numpy(x), torch.from_numpy(y), obj


def gen_contenido(rng, B, NK=8):
    x = np.zeros((B, TT, NK + 2), np.float32); y = np.full((B, TT), np.nan, np.float32); obj = np.zeros(B, int)
    for b in range(B):
        pos = rng.choice(TT - 11, NK, replace=False); val = rng.choice([-1.0, 1.0], NK)
        x[b, pos, np.arange(NK)] = 1.0; x[b, pos, NK] = val
        q = rng.integers(NK); x[b, -1, q] = 1.0; x[b, -1, NK + 1] = 1.0; y[b, -1] = float(val[q] > 0); obj[b] = pos[q]
    return torch.from_numpy(x), torch.from_numpy(y), obj


class Nula(nn.Module):
    def forward(self, s, diag=None): return torch.zeros_like(s), [], []


class TIA(nn.Module):
    def __init__(self, C, con_att=True):
        super().__init__(); self.red = T2.RedTIA(C, T=TT)
        if not con_att: self.red.attn = Nula()
        self.con_att = con_att
    def logits(self, x): return self.red.todo(x)[0]
    def tras_paso(self):
        if self.con_att: T2.proyectar_schur(self.red)
    def pesos_ultima(self, x):
        r = self.red; B, T, C = x.shape
        s_in = torch.cat([torch.sigmoid(x), torch.sigmoid(-x)], -1)
        c_e = (r.in_proj(s_in) + r.pe_scale * r.pos_enc[None, :T])[..., None].expand(B, T, T2.DM, T2.TS); s0 = r.ts_embed(c_e)[2]
        return pesos(r.attn, s0)[0][:, :, -1, :]                                               # [B, H, T]


class Softmax(nn.Module):
    """Control: un bloque Transformer estandar (atencion softmax causal de 4 cabezas, d 32, FFN 64) con el mismo codificador y PE."""
    def __init__(self, C):
        super().__init__(); r = T2.RedTIA(C, T=TT); self.register_buffer('pos_enc', r.pos_enc.clone())
        self.inp = nn.Linear(2 * C, T2.DM); self.att = nn.MultiheadAttention(T2.DM, T2.NH, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(T2.DM), nn.LayerNorm(T2.DM); self.ff = nn.Sequential(nn.Linear(T2.DM, T2.DFF), nn.GELU(), nn.Linear(T2.DFF, T2.DM)); self.out = nn.Linear(T2.DM, 1)
    def logits(self, x):
        T = x.shape[1]; h = self.inp(torch.cat([torch.sigmoid(x), torch.sigmoid(-x)], -1)) + 0.3 * self.pos_enc[None, :T]
        m = torch.triu(torch.ones(T, T, dtype=torch.bool), 1); a, _ = self.att(h, h, h, attn_mask=m); h = self.n1(h + a); h = self.n2(h + self.ff(h)); return self.out(h)[..., 0]
    def tras_paso(self): pass


def entrenar_y_medir(nombre, hacer, gen, pasos, semilla):
    torch.manual_seed(semilla); net = hacer(); opt = torch.optim.Adam(net.parameters(), lr=LR); rng = np.random.default_rng(semilla); t0 = time.process_time(); hist = []
    net.train()
    for paso in range(pasos):
        x, y, _ = gen(rng, BATCH); lg = net.logits(x); m = ~torch.isnan(y); loss = F.binary_cross_entropy_with_logits(lg[m], y[m])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP); opt.step(); net.tras_paso()
        if paso % 100 == 0 or paso == pasos - 1:
            hist.append((paso, round(float(loss), 4))); print(f'{nombre} paso {paso} loss {float(loss):.4f} cpu {time.process_time() - t0:.0f}s', flush=True)
    net.eval(); x, y, obj = gen(np.random.default_rng(semilla + 777), N_EVAL)
    with torch.no_grad():
        lg = torch.cat([net.logits(x[j:j + 250]) for j in range(0, N_EVAL, 250)])
        r = {'acierto_ultima': float(((lg[:, -1] > 0).float() == y[:, -1]).float().mean()), 'historial': hist, 'cpu_s': round(time.process_time() - t0, 1)}
        m = ~torch.isnan(y); r['acierto_todas_etiquetadas'] = float(((lg[m] > 0).float() == y[m]).float().mean())
        if isinstance(net, TIA) and net.con_att:
            A = torch.cat([net.pesos_ultima(x[j:j + 250]) for j in range(0, N_EVAL, 250)])          # [N, H, T]
            w = A[torch.arange(N_EVAL), :, torch.from_numpy(obj)]                                    # peso en la posicion correcta [N, H]
            hb = int(w.mean(0).argmax()); r['peso_en_objetivo_por_cabeza'] = [round(float(v), 4) for v in w.mean(0)]
            r['mejor_cabeza'] = hb; r['argmax_en_objetivo_mejor_cabeza'] = float((A[:, hb].argmax(-1) == torch.from_numpy(obj)).float().mean())
            ok = ((lg[:, -1] > 0).float() == y[:, -1]); r['peso_objetivo_acierto_vs_fallo'] = [float(w[ok, hb].mean()) if ok.any() else None, float(w[~ok, hb].mean()) if (~ok).any() else None]
    return r


def main(dir_ref, salida, pasos=800):
    import recursos; recursos.limitar(); os.makedirs(salida, exist_ok=True); torch.set_num_threads(1); res = {'config': {'SEM': SEM, 'BATCH': BATCH, 'LR': LR, 'T': TT, 'K_POS': K_POS, 'pasos': pasos}}
    res['P1_fidelidad'] = p1_fidelidad(dir_ref); print('P1', json.dumps(res['P1_fidelidad']), flush=True)
    res['P2_P5'] = p2_p5(); print('P2-P5', json.dumps(res['P2_P5']), flush=True)
    for clave, gen, C in (('P6_posicional', gen_posicional, 4), ('P7_contenido', gen_contenido, 10)):
        res[clave] = {nom: entrenar_y_medir(f'{clave}:{nom}', hacer, gen, pasos, SEM + 10 + j) for j, (nom, hacer) in enumerate(
            (('TIA_completa', lambda C=C: TIA(C)), ('TIA_sin_atencion', lambda C=C: TIA(C, False)), ('control_softmax', lambda C=C: Softmax(C))))}
        json.dump(res, open(os.path.join(salida, 'PRUEBAS_ATENCION.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    p6, p7 = res['P6_posicional'], res['P7_contenido']
    res['VEREDICTO'] = {
        'P1_fiel_al_original': res['P1_fidelidad']['PASA'], 'P2_P5_estructura': res['P2_P5']['PASA_P2_P5'],
        'P6_valida': p6['control_softmax']['acierto_ultima'] >= 0.90,
        'P6_funcional': p6['TIA_completa']['acierto_ultima'] >= 0.90 and p6['TIA_sin_atencion']['acierto_ultima'] <= 0.60,
        'P6_concentra': max(p6['TIA_completa']['peso_en_objetivo_por_cabeza']) >= 0.5,
        'P7_valida': p7['control_softmax']['acierto_ultima'] >= 0.90,
        'P7_funcional': p7['TIA_completa']['acierto_ultima'] >= 0.80 and p7['TIA_sin_atencion']['acierto_ultima'] <= 0.60}
    json.dump(res, open(os.path.join(salida, 'PRUEBAS_ATENCION.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print('VEREDICTO', json.dumps(res['VEREDICTO']), flush=True); print('FIN_PRUEBAS_ATENCION', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 800)
