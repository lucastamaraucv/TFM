"""TIA-FIX (pedido del usuario 2026-10-18 ≈ 18:30 UTC: «enfocate en solucionar TIA-LIF y que su mecanismo de atencion funcione").
Plan y criterios: plans/PLAN_TIAFIX_ATENCION.md. NO modifica tialif_2h.py ni tialif_variantes.py (congelados por H-1MIN / historicos).

Fase A = ESCALERA de diagnostico en P7 (memoria asociativa por CONTENIDO, ya CALIBRADA: el Transformer softmax de control acierta 1,000 con 4000 pasos y
2 semillas; tiafix_calibrar.py). Cada peldano cambia UNA pieza sobre el anterior (acumulativo) y hay 3 referencias que aislan donde se pierde el contenido:
  E0 = TIA-2H tal cual (espigas + ganador-se-lo-lleva + clamp)              = M0
  E1 = E0 + gradiente vivo en delta y alpha1_att (proyeccion tras el paso)  = M1 (delta_max 2/48)
  E2 = E1 + dendrita de V viva (umbral de dendrita de V como el de Q y K: p_vth_d = -2,0; el original lo dejo en 0 -> umbral 0,694 y v_sd ~ 0)
  E3 = E2 + similitud CONTINUA sobre la membrana de Q y K / sqrt(dk)      (M2 con la dendrita viva)
  E4 = E3 + seleccion SUAVE (softmax con temperatura aprendible) en lugar del ganador-se-lo-lleva de 6 rondas (M3 con la dendrita viva)
  R_STD     = la MISMA red de TIA con una atencion softmax ESTANDAR continua sobre la tasa de s0 (si falla, el cuello esta FUERA de la atencion)
  R_ORACULO = E0 con los pesos de la ultima fila IMPUESTOS en la posicion correcta (si falla, la via del VALOR no transporta el contenido)
  R_SIN     = la red sin atencion (suelo)
  R_SOFTMAX = el Transformer softmax de control (techo; validez de la tarea)
Uso: python tiafix_atencion.py control
     python tiafix_atencion.py escalera <salida_dir> <brazos separados por coma> [pasos=4000] [semilla=20261209]"""
import json, os, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import tialif_2h as T2
import tialif_variantes as TV
import tialif_2h_pruebas_atencion as PA

BATCH, LR, CLIP, TT, N_EVAL = 32, 2e-3, 0.5, 32, 2000
INTERVENCION_FILAS = True                                                                             # Fase C2 (r305): la intervencion admite filas_intervenidas = k
CFG = {'E0': dict(sim='espigas', pesos='wta', param='clamp', ln=False, v_dend=False),
       'E1': dict(sim='espigas', pesos='wta', param='proy', ln=False, v_dend=False),
       'E2': dict(sim='espigas', pesos='wta', param='proy', ln=False, v_dend=True),
       'E3': dict(sim='membrana', pesos='wta', param='proy', ln=False, v_dend=True),
       'E4': dict(sim='membrana', pesos='softmax', param='proy', ln=False, v_dend=True),
       'R_ORACULO': dict(sim='espigas', pesos='oraculo', param='clamp', ln=False, v_dend=False),
       'R_STD': dict(sim='lineal', pesos='softmax', param='proy', ln=False, v_dend=False),      # revisión r292: softmax estandar con la MISMA via de valor y salida TS-LIF
       'R_COMPUERTA': dict(sim='espigas', pesos='identidad', param='clamp', ln=False, v_dend=False),   # revisión r294: compuerta viva, atencion sin agregar
       # Fase B PROPUESTA (codificador; pendiente de revisión): el codificador de espigas esta muerto en P7 (41-91 % de canales sin disparar)
       'F1': dict(sim='espigas', pesos='wta', param='proy', ln=False, v_dend=True, enc_ln=True),                   # E2 + codificador normalizado
       'F2': dict(sim='membrana', pesos='softmax', param='proy', ln=False, v_dend=True, enc_ln=True),              # E4 + codificador normalizado
       'F3': dict(sim='lineal', pesos='softmax', param='proy', ln=False, v_dend=False, enc_ln=True),               # R_STD + codificador normalizado
       'F4': dict(sim='lineal', pesos='softmax', param='proy', ln=False, v_dend=True, enc_ln=True, qk='corriente')}  # Q/K desde la corriente; V espigas
BRAZOS = tuple(CFG) + ('R_CONT', 'R_SIN', 'R_SOFTMAX')
GRAD_N = ('delta_d', 'delta_s', 'p_alpha1_att', 'p_tau', 'rpb', 'p_omega')


class AtencionFix(TV.AtencionVar):
    """AtencionVar (= AtencionTIA con M0) con la configuracion explicita, la dendrita de V opcional y pesos de oraculo opcionales."""
    def __init__(self, cfg, T=TT):
        super().__init__('M1', T=T); self.cfg = dict(cfg); self.obj = None
        if cfg['v_dend']:
            with torch.no_grad(): self.ts_v.p_vth_d.fill_(-2.0)
    def forward(self, s, diag=None):
        cfg = self.cfg; B, T, D, Ts = s.shape; H, dk = self.H, self.dk
        cv = torch.tril(torch.ones(T, T, dtype=s.dtype))[None, None]
        proy = lambda capas, z: torch.stack([T2.lineal_t(l, z) for l in capas], 1)
        zqk = s if getattr(self, 'qk_entrada', None) is None else self.qk_entrada                     # Fase B 'corriente': Q y K desde la corriente previa a la espiga
        c_q, c_k, c_v = proy(self.w_q, zqk), proy(self.w_k, zqk), proy(self.w_v, s)
        q_sd, q_ss, _, q_vd, q_vs = TV.tslif_v(self.ts_q, c_q); k_sd, k_ss, _, k_vd, k_vs = TV.tslif_v(self.ts_k, c_k); v_sd, v_ss, _ = self.ts_v(c_v)
        om = torch.sigmoid(self.p_omega)[None, :, None, None]
        if cfg['sim'] == 'espigas':
            sim = (om * torch.einsum('bhikt,bhjkt->bhij', q_sd, k_sd) + (1 - om) * torch.einsum('bhikt,bhjkt->bhij', q_ss, k_ss)) / (dk * Ts)
        elif cfg['sim'] == 'lineal':                                                                  # R_STD: Q y K lineales continuos (w_q, w_k sobre la tasa de s), sin TS-LIF
            sim = torch.einsum('bhik,bhjk->bhij', c_q.mean(-1), c_k.mean(-1)) / dk ** 0.5
        else:
            sim = (om * torch.einsum('bhik,bhjk->bhij', q_vd.mean(-1), k_vd.mean(-1)) + (1 - om) * torch.einsum('bhik,bhjk->bhij', q_vs.mean(-1), k_vs.mean(-1))) / dk ** 0.5
        idx = torch.arange(T); rel = (idx[:, None] - idx[None, :]).clamp(-self.R, self.R) + self.R
        score = sim + self.rpb[:, rel][None] + torch.where(cv > 0, 0.0, -1e9)
        b4 = lambda v: v[None, :, None, None]
        if cfg['pesos'] == 'wta':
            if cfg['param'] == 'clamp':
                a1 = b4(torch.sigmoid(self.p_alpha1_att.clamp(max=0.0))); dd, ds = b4(self.delta_d.clamp(1e-4, 0.010)), b4(self.delta_s.clamp(1e-4, 0.010))
            else:
                a1 = b4(torch.sigmoid(self.p_alpha1_att)); dd, ds = b4(self.delta_d), b4(self.delta_s)
            a2, b1, b2 = b4(torch.sigmoid(self.p_alpha2_att)), b4(self.beta1_att), b4(self.beta2_att)
            g1, g2, vt, ka = b4(F.softplus(self.p_gamma1_att)), b4(F.softplus(self.p_gamma2_att)), b4(F.softplus(self.p_vth_att) + 1e-3), b4(torch.sigmoid(self.p_kappa_att))
            ud = us = sd = ss = acc = torch.zeros_like(score)
            for _ in range(self.A):
                ud = a1 * ud + b1 * us + (1 - a1) * score - g1 * vt * sd; tau_d = (T2.MaxLSE.apply(ud) - dd).clamp(max=1.5); sd = T2.Escalon.apply(ud - tau_d) * cv
                us = a2 * us + b2 * ud + (1 - a2) * score - g2 * vt * ss; tau_s = (T2.MaxLSE.apply(us) - ds).clamp(max=1.5); ss = T2.Escalon.apply(us - tau_s) * cv
                acc = acc + ka * sd + (1 - ka) * ss; ud = ud - g1 * vt * sd; us = us - g2 * vt * ss
            acc = acc * cv; a = (acc / acc.sum(-1, keepdim=True).clamp(min=1e-8)).clamp(0.0, T2.CMAX)
        elif cfg['pesos'] == 'softmax':
            tau = b4(F.softplus(self.p_tau) + 0.05); a = torch.softmax(score / tau, -1) * cv; acc = a
        elif cfg['pesos'] == 'identidad':                                                             # R_COMPUERTA (revisión r294): cada posicion se atiende a si misma
            a = torch.eye(T, dtype=s.dtype)[None, None].expand(B, H, T, T); acc = a                    # -> la atencion no agrega; la compuerta g(historia) sigue activa
        elif cfg['pesos'] == 'oraculo':                                                               # oraculo: la ultima fila en el objetivo, el resto en si misma
            a = torch.eye(T, dtype=s.dtype)[None, None].repeat(B, H, 1, 1); a[:, :, -1, :] = 0.0
            a[torch.arange(B)[:, None], torch.arange(H)[None, :], -1, torch.as_tensor(self.obj)[:, None]] = 1.0; acc = a
        else: raise ValueError(f"pesos desconocidos: {cfg['pesos']}")
        # revisión r295: INTERVENCION causal en la ultima fila (solo evaluacion). 2026-10-18 20:15 UTC: estaba ENTRE el elif y el else del oraculo, que quedo
        # colgado de este if (todas las variantes habrian usado los pesos del oraculo); lo detecto el control de la bateria. La Fase A no estaba afectada.
        if getattr(self, 'intervencion', None) is not None:
            a = a.clone()
            for i in range(T - getattr(self, 'filas_intervenidas', 1), T):                            # Fase C2 (r305): las k ultimas filas, causal (0..i); k = 1 = la de C
                fila, n = a[:, :, i, :i + 1], i + 1
                if self.intervencion == 'uniforme': a[:, :, i, :n] = 1.0 / n
                else:                                                                                 # 'permutada': mismos pesos, posiciones al azar dentro de 0..i (semilla fija por fila)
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


class AtencionEstandar(nn.Module):
    """R_CONT (referencia DESCRIPTIVA; revisión r292: no sirve para localizar el cuello porque se salta la via de V, ts_out, w_o y ts_o): atencion softmax causal
    estandar (4 cabezas, d 32) sobre la TASA de s0 (media de los micro-pasos); salida continua repetida en los Ts micro-pasos."""
    def __init__(self, T=TT):
        super().__init__(); self.mha = nn.MultiheadAttention(T2.DM, T2.NH, batch_first=True); self.guardar, self.a_guardada, self.obj = False, None, None
    def forward(self, s, diag=None):
        T = s.shape[1]; h = s.mean(-1); m = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        o, w = self.mha(h, h, h, attn_mask=m, need_weights=True, average_attn_weights=False)
        if self.guardar: self.a_guardada = w.detach()
        return o[..., None].expand_as(s), [], []


class RedTIAFix(T2.RedTIA):
    """Fase B (codificador): RedTIA.todo identica salvo (a) enc_ln: LayerNorm por posicion de la corriente del codificador ANTES de su TS-LIF (Spikformer:
    normalizar antes de la neurona de espigas; causal porque normaliza los DM canales de cada posicion) y (b) qk='corriente': Q y K de la atencion se
    proyectan desde esa corriente continua en lugar de las espigas s0 (MA-SNN: atencion sobre la membrana); V sigue saliendo de las espigas s0."""
    def __init__(self, C, T=TT, enc_ln=False, qk='s0'):
        super().__init__(C, T=T); self.ln_enc = nn.LayerNorm(T2.DM) if enc_ln else None; self.qk = qk
    def todo(self, x):
        B, T, C = x.shape
        s_in = torch.cat([torch.sigmoid(x), torch.sigmoid(-x)], -1)
        c0 = self.in_proj(s_in) + self.pe_scale * self.pos_enc[None, :T]
        if self.ln_enc is not None: c0 = self.ln_enc(c0)
        c_e = c0[..., None].expand(B, T, T2.DM, T2.TS)
        e_sd, e_ss, s0 = self.ts_embed(c_e)
        if self.qk == 'corriente': self.attn.qk_entrada = c_e
        at, cur_a, sch_a = self.attn(s0, self.diag)
        pool = s0.mean(-1).mean(-1); m = torch.tril(torch.ones(T, T, dtype=x.dtype))
        g = 0.02 + 0.98 * torch.diagonal(torch.sigmoid(self.W_ta1(F.relu(self.W_ta0(pool[:, None, :] * m[None])))), dim1=1, dim2=2)
        z = s0 + at * g[..., None, None]
        c1 = T2.lineal_t(self.w1, z); _, _, f1 = self.ts_ff1(c1); c2 = T2.lineal_t(self.w2, f1); _, _, f2 = self.ts_ff2(c2)
        r_sd, r_ss, out = self.ts_res(f2 + z)
        oa = out.mean(-1); cs = torch.cumsum(oa, 1); cs0 = torch.cat([torch.zeros_like(cs[:, :T2.KR]), cs[:, :-T2.KR]], 1)
        ok = (cs - cs0) / torch.clamp(torch.arange(1, T + 1), max=T2.KR).view(1, -1, 1).to(x.dtype)
        aa = at.mean(-1); la = self.readout_att(self.drop(aa))[..., 0]
        logit = self.readout(self.drop(ok))[..., 0] + la + self.readout_skip(x)[..., 0]
        if self.diag is not None:
            dg = self.diag
            for nom, v in (('embed_sd', e_sd), ('embed_ss', e_ss), ('res_sd', r_sd), ('res_ss', r_ss), ('ff1', f1), ('ff2', f2)): dg.setdefault(nom, []).append(float(v.mean()))
            dg.setdefault('embed_muertas', []).append(float((s0.amax((0, 1, 3)) == 0).float().mean())); dg.setdefault('res_muertas', []).append(float((out.amax((0, 1, 3)) == 0).float().mean()))
            dg.setdefault('g_t_media', []).append(float(g.mean()))
        cur = [c_e, s0] + cur_a + [c1, c2, f2 + z]
        sch = [self.ts_embed.schur()] + sch_a + [self.ts_ff1.schur(), self.ts_ff2.schur(), self.ts_res.schur()]
        return logit, la, torch.cat([ok[:, -1], aa[:, -1]], 1), cur, sch


class Red(nn.Module):
    def __init__(self, brazo, C):
        super().__init__(); self.brazo = brazo
        if brazo == 'R_SOFTMAX': self.ctl = PA.Softmax(C); return
        cfg = CFG.get(brazo, {})
        self.red = RedTIAFix(C, T=TT, enc_ln=cfg.get('enc_ln', False), qk=cfg.get('qk', 's0')) if (cfg.get('enc_ln') or cfg.get('qk')) else T2.RedTIA(C, T=TT)
        if brazo in CFG: self.red.attn = AtencionFix(CFG[brazo], T=TT)
        elif brazo == 'R_CONT': self.red.attn = AtencionEstandar(T=TT)
        elif brazo == 'R_SIN': self.red.attn = PA.Nula()
    def logits(self, x, obj=None):
        if self.brazo == 'R_SOFTMAX': return self.ctl.logits(x)
        if hasattr(self.red.attn, 'obj'): self.red.attn.obj = obj
        return self.red.todo(x)[0]
    def tras_paso(self):
        if self.brazo in CFG: T2.proyectar_schur(self.red); self.red.attn.proyectar()
    def pesos_ultima(self, x, obj):
        """Pesos de la ULTIMA fila (la que predice): [B, H, T]."""
        at = self.red.attn; at.guardar = True; self.logits(x, obj); at.guardar = False; return at.a_guardada[:, :, -1, :]


def entrenar(brazo, C, gen, pasos, semilla):
    torch.manual_seed(semilla); net = Red(brazo, C); opt = torch.optim.Adam(net.parameters(), lr=LR); rng = np.random.default_rng(semilla); t0 = time.process_time()
    hist, G = [], {}; net.train()
    for paso in range(pasos):
        x, y, obj = gen(rng, BATCH); lg = net.logits(x, obj); m = ~torch.isnan(y); loss = F.binary_cross_entropy_with_logits(lg[m], y[m])
        opt.zero_grad(); loss.backward()
        if paso >= pasos - 100 and brazo != 'R_SOFTMAX':                                              # salud: |gradiente| medio en los ultimos 100 pasos
            for n, p in net.red.attn.named_parameters():
                if n.split('.')[-1] in GRAD_N or n.split('.')[0] in ('w_q', 'w_k', 'w_v'):
                    G.setdefault(n.split('.')[0] if n.split('.')[0] in ('w_q', 'w_k', 'w_v') else n, []).append(0.0 if p.grad is None else float(p.grad.abs().mean()))
        torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP); opt.step(); net.tras_paso()
        if paso % 200 == 0 or paso == pasos - 1:
            hist.append((paso, round(float(loss), 4))); print(f'{brazo} paso {paso} loss {float(loss):.4f} cpu {time.process_time() - t0:.0f}s', flush=True)
    net.eval(); return net, hist, round(time.process_time() - t0, 1), {k: float(np.mean(v)) for k, v in G.items()}


def medir(net, gen, semilla):
    x, y, obj = gen(np.random.default_rng(semilla + 777), N_EVAL)
    with torch.no_grad():
        lg = torch.cat([net.logits(x[j:j + 250], obj[j:j + 250]) for j in range(0, N_EVAL, 250)])
        r = {'acierto_ultima': float(((lg[:, -1] > 0).float() == y[:, -1]).float().mean())}
        if net.brazo in ('R_SOFTMAX', 'R_SIN'): return r
        A = torch.cat([net.pesos_ultima(x[j:j + 250], obj[j:j + 250]) for j in range(0, N_EVAL, 250)]); o = torch.as_tensor(obj)   # A = ULTIMA fila [N, H, T]
        w = A[torch.arange(N_EVAL), :, o]; hb = int(w.mean(0).argmax())                               # w[n, h] = A[n, h, obj[n]] (indices avanzados -> [N, H])
        r.update({'peso_en_objetivo_por_cabeza': [round(float(v), 4) for v in w.mean(0)], 'argmax_en_objetivo_mejor_cabeza': float((A[:, hb].argmax(-1) == o).float().mean()),
                  'peso_max_medio_ultima_fila': float(A.max(-1).values.mean())})
        net.red.diag = {}; net.logits(x[:250], obj[:250]); r['tasas'] = {k: round(float(np.mean(v)), 4) for k, v in net.red.diag.items()}; net.red.diag = None
    return r


def control():
    """E0 == AtencionTIA (mismos pesos); R_ORACULO pone 1 en el objetivo; gradientes de delta y alpha1_att: 0 en E0, no nulos en E1-E4."""
    torch.manual_seed(0); ref = T2.AtencionTIA(T=TT); e0 = AtencionFix(CFG['E0']); e0.load_state_dict(ref.state_dict(), strict=False)
    s = (torch.rand(4, TT, T2.DM, T2.TS) < 0.3).float()
    with torch.no_grad(): print('E0 == AtencionTIA:', bool(torch.equal(ref(s)[0], e0(s)[0])))
    for b in ('E0', 'E1', 'E2', 'E3', 'E4'):
        torch.manual_seed(1); m = AtencionFix(CFG[b]); o = m(s)[0]; (o * torch.randn_like(o)).sum().backward()
        cero = [n for n in ('delta_d', 'delta_s', 'p_alpha1_att', 'p_tau', 'rpb', 'p_omega') if getattr(m, n).grad is None or float(getattr(m, n).grad.abs().sum()) == 0]
        print(b, 'umbral dendrita V %.3f' % float(F.softplus(m.ts_v.p_vth_d[0]) + 1e-3), '| gradiente exactamente 0 en:', cero)
    m = AtencionFix(CFG['R_ORACULO']); m.obj = np.array([3, 7, 0, 20]); m.guardar = True; m(s)
    print('oraculo: ultima fila en el objetivo:', bool((m.a_guardada[torch.arange(4), :, -1, torch.as_tensor(m.obj)] == 1).all()), '| filas suman 1:', bool(torch.allclose(m.a_guardada.sum(-1), torch.ones(1))))
    # Fase B: RedTIAFix sin cambios (enc_ln=False, qk='s0') == RedTIA, mismos pesos y misma salida; con enc_ln la corriente queda normalizada por posicion
    torch.manual_seed(4); ra = T2.RedTIA(10, T=TT).eval(); rb = RedTIAFix(10, T=TT).eval(); rb.load_state_dict(ra.state_dict(), strict=False); xx = torch.randn(3, TT, 10)
    with torch.no_grad(): print('RedTIAFix sin cambios == RedTIA:', bool(torch.equal(ra.todo(xx)[0], rb.todo(xx)[0])))
    for b in ('F1', 'F2', 'F3', 'F4'):
        torch.manual_seed(5); n = Red(b, 10).eval()
        with torch.no_grad(): n.red.diag = {}; n.logits(xx, None); print(b, 'muertas del codificador al inicio', round(n.red.diag['embed_muertas'][0], 3), '| qk:', n.red.qk)
    # revisión r292: las METRICAS de atencion con pesos CONOCIDOS. Oraculo -> peso en el objetivo 1 en las 4 cabezas y argmax 1; R_STD sin entrenar -> ~1/32 (uniforme)
    torch.manual_seed(2); r = medir(Red('R_ORACULO', 10).eval(), PA.gen_contenido, 5)
    assert r['peso_en_objetivo_por_cabeza'] == [1.0] * 4 and r['argmax_en_objetivo_mejor_cabeza'] == 1.0, r
    torch.manual_seed(2); r2 = medir(Red('R_STD', 10).eval(), PA.gen_contenido, 5)
    print('metricas con pesos conocidos OK (oraculo 1,0 / 1,0); R_STD sin entrenar: peso en objetivo', r2['peso_en_objetivo_por_cabeza'], 'max fila', round(r2['peso_max_medio_ultima_fila'], 3))


def escalera(salida, brazos, pasos=4000, semilla=20261209):
    import recursos; recursos.limitar(); torch.set_num_threads(1); os.makedirs(salida, exist_ok=True)
    for b in brazos:
        f = os.path.join(salida, f'P7_{b}_{pasos}_{semilla}.json')
        if os.path.exists(f): print('ya existe', f, flush=True); continue
        net, hist, cpu, G = entrenar(b, 10, PA.gen_contenido, pasos, semilla)
        r = {'brazo': b, 'cfg': CFG.get(b), 'pasos': pasos, 'semilla': semilla, 'cpu_s': cpu, 'historial': hist, 'grad_medio_ultimos_100': G, **medir(net, PA.gen_contenido, semilla)}
        json.dump(r, open(f, 'w', encoding='utf-8'), indent=1, ensure_ascii=False); print('RES', b, r['acierto_ultima'], cpu, flush=True)
    print('FIN_ESCALERA', ','.join(brazos), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'control': control()
    else: escalera(sys.argv[2], sys.argv[3].split(','), *(int(v) for v in sys.argv[4:6]))
