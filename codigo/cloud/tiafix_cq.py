"""Cabeza de CONSULTA CONSTANTE para TIA-LIF-MS (candidata CONDICIONAL de PREREG_TIALIFMS_MEJORA_PLANTADO.md §5c; revisión r318-r319; propuesta B de la otra IA;
modelo de Barnfield, Cui y Lu 2025). NO se lanza sin su propio cribado aprobado por revisión.
Idea: para «buscar el minuto mas extremo» la consulta no debe depender del token actual. Puntuacion por posicion s_j = w_h^T SiLU(W x_j) + b_h(t - j),
con x_j = [rasgos, log(1 + |rasgos|) estandarizado] (la entrada de ULT_MAGG, 32 canales), softmax CAUSAL sobre j <= t por cabeza, valor lineal de x_j y una
lectura lineal que se SUMA al logit de la red F2 (que conserva su atencion de espigas). Inicio de la lectura en 0: al empezar, la red es la F2 sin cambios.
Brazos: MS = RedMSCQ (F2 + cabeza CQ) con la perdida ULT y la entrada ULT_MAGG; MS_SIN = el de ULT_MAGG (mismos canales, sin atencion).
Uso: python tiafix_cq.py control | entrenar <semilla> <epocas> [uniforme] | diag <npz>"""
import json, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI); sys.path.insert(0, os.path.join(AQUI, '..'))
import tialif_2h as T2                                                                            # importa recursos antes que numpy
import h1min_tia as HT
import tiafix_real as TR
import tiafix_plantado as PL
import tiafix_mejora as MJ
import tiafix_mejora2 as M2
import tiafix_atencion as TA
import numpy as np, torch
import torch.nn as nn, torch.nn.functional as F

H_CQ, D_CQ, V_CQ = 4, 16, 8


class CabezaCQ(nn.Module):
    def __init__(self, C, T=HT.T_MIN):
        super().__init__(); self.T = T
        self.f = nn.Linear(C, D_CQ); self.s = nn.Linear(D_CQ, H_CQ); self.b_rel = nn.Parameter(torch.zeros(H_CQ, T))   # b_h(retardo 0..T-1)
        self.v = nn.Linear(C, H_CQ * V_CQ); self.out = nn.Linear(H_CQ * V_CQ, 1); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.intervencion, self.guardar, self.a_guardada = None, False, None
    def forward(self, x):
        B, T, C = x.shape; s = self.s(F.silu(self.f(x)))                                         # [B, T, H]: depende SOLO del token j (consulta constante)
        i = torch.arange(T); ret = (i[:, None] - i[None, :]).clamp(min=0)                        # retardo t - j
        sc = s.permute(0, 2, 1)[:, :, None, :] + self.b_rel[:, ret][None]                         # [B, H, t, j]
        causal = i[None, :] <= i[:, None]; a = torch.softmax(sc.masked_fill(~causal, -1e9), -1) * causal
        if self.intervencion == 'uniforme': a = causal.to(x.dtype).expand(B, H_CQ, T, T) / causal.sum(-1, keepdim=True)
        elif self.intervencion == 'permutada':
            g = torch.Generator().manual_seed(54321); a = a.clone()
            for t in range(T):
                perm = torch.stack([torch.randperm(t + 1, generator=g) for _ in range(B)]); a[:, :, t, :t + 1] = torch.gather(a[:, :, t, :t + 1], 2, perm[:, None, :].expand(B, H_CQ, t + 1))
        if self.guardar: self.a_guardada = a.detach()
        v = self.v(x).view(B, T, H_CQ, V_CQ).permute(0, 2, 1, 3)                                   # [B, H, T, V]
        o = torch.einsum('bhtj,bhjv->bthv', a, v).reshape(B, T, H_CQ * V_CQ)
        return self.out(o)[..., 0], o


class RedMSCQ(TA.RedTIAFix):
    """RedTIAFix (F2) + CabezaCQ: logit = logit_F2 + logit_CQ en cada posicion; los rasgos de la lectura HIB anaden la salida CQ de la ultima posicion."""
    def __init__(self, C, T=HT.T_MIN, enc_ln=True):
        super().__init__(C, T=T, enc_ln=enc_ln); self.attn = TA.AtencionFix(TA.CFG['F2'], T=T); self.cq = CabezaCQ(C, T=T)
    def todo(self, x):
        logit, la, ras, cur, sch = super().todo(x); lq, o = self.cq(x)
        return logit + lq, la, torch.cat([ras, o[:, -1]], 1), cur, sch


_CQ_UNIFORME = {'si': False}


def hacer_red_cq(variante, C):
    if variante == 'MS':
        red = RedMSCQ(C, T=HT.T_MIN, enc_ln=True)
        if _CQ_UNIFORME['si']: red.cq.intervencion = 'uniforme'                                    # control de capacidad (revisión r320): misma rama, pesos uniformes
        return red
    return TR.RedMSSinAtencion(C, T=HT.T_MIN, enc_ln=True)


def entrenar(semilla, epocas, uniforme=False, d=M2.DIRM2):
    """ULT_MAGG + cabeza CQ, brazo MS (el MS_SIN es el de ULT_MAGG con el mismo tope de epocas). uniforme=True: CONTROL de capacidad (revisión r320) = la misma
    rama CQ (mismos valores V x_j y lectura) con pesos temporales UNIFORMES causales fijos en entrenamiento y evaluacion (sin seleccion aprendida)."""
    nom = 'ULT_MAGG_CQU' if uniforme else 'ULT_MAGG_CQ'; _CQ_UNIFORME['si'] = uniforme
    os.makedirs(d, exist_ok=True); fin = M2.fichero2(nom, epocas, 'MS', semilla, d); tmp = fin[:-4] + '_tmp.npz'
    if os.path.exists(fin): print('ya existe', fin, flush=True); return
    HT.datos = M2.con_magnitud_general(MJ.datos_regla(1, 1.0)); HT.perdida_mascara = MJ.solo_ultima; HT.MAX_EP_MIN = epocas; TR.hacer_red = hacer_red_cq
    print('MEJORA_CQ', nom, 'epocas', epocas, 'semilla', semilla, flush=True)
    TR.entrenar(PL.CONJ, PL.BB, semilla, 'MS', tmp)
    os.replace(tmp[:-4] + '_pesos.pt', fin[:-4] + '_pesos.pt'); os.replace(tmp, fin); print('FIN_MEJORA_CQ', os.path.basename(fin), flush=True)


def control():
    """(1) con la lectura CQ en 0 (inicio), RedMSCQ = RedTIAFix F2 bit a bit (mismos pesos comunes); (2) causalidad de la cabeza: cambiar x en t' > t no
    cambia su salida en t; (3) la puntuacion de la cabeza no depende del token de la ultima posicion salvo en j = T-1 (consulta constante);
    (4) intervencion uniforme = media causal; (5) con una puntuacion afilada por |x_9|, la cabeza elige el argmax de |x_9| (sanidad del enrutado)."""
    torch.manual_seed(0); C, T, B = 32, HT.T_MIN, 5; x = torch.randn(B, T, C)
    base = TA.RedTIAFix(C, T=T, enc_ln=True); base.attn = TA.AtencionFix(TA.CFG['F2'], T=T); red = RedMSCQ(C, T=T)
    red.load_state_dict({**red.state_dict(), **base.state_dict()}); base.eval(); red.eval()
    with torch.no_grad():
        assert torch.equal(base.todo(x)[0], red.todo(x)[0]), 'CQ con lectura 0 cambia el logit'
        cq = red.cq; nn.init.normal_(cq.out.weight); x2 = x.clone(); x2[:, 20:] += 5.0
        assert torch.allclose(cq(x)[0][:, :20], cq(x2)[0][:, :20]), 'la cabeza CQ no es causal'
        cq.guardar = True; cq(x); a1 = cq.a_guardada.clone(); x3 = x.clone(); x3[:, -1] += 3.0; cq(x3); a3 = cq.a_guardada
        s1, s3 = cq.s(F.silu(cq.f(x))), cq.s(F.silu(cq.f(x3))); assert torch.equal(s1[:, :-1], s3[:, :-1]), 'la puntuacion depende del token actual'
        cq.intervencion = 'uniforme'; cq(x); au = cq.a_guardada; cq.intervencion = None
        assert torch.allclose(au[:, :, -1, :], torch.full((B, H_CQ, T), 1.0 / T)), 'intervencion uniforme'
        W = torch.zeros(D_CQ, C); W[0, 9], W[1, 9] = 1.0, -1.0; cq.f.weight.copy_(W); cq.f.bias.zero_()   # SiLU(x)+SiLU(-x) ~ |x|
        cq.s.weight.zero_(); cq.s.weight[:, 0] = 40.0; cq.s.weight[:, 1] = 40.0; cq.s.bias.zero_(); cq.b_rel.zero_(); cq.b_rel[:, :10] = -1e4          # solo retardos >= 10
        cq(x); jmax = x[:, :T - 10, 9].abs().argmax(1); amax = cq.a_guardada[:, 0, -1, :].argmax(1)
        assert torch.equal(jmax, amax), (jmax, amax)
    print('CONTROL_CQ_OK: lectura 0 = F2 bit a bit; causal; consulta constante; intervencion uniforme; enruta al argmax de |x_9| en los retardos 10..31', flush=True)


def diag(f):
    """Atribucion de la red CQ: AUC normal; intervencion uniforme/permutada de la cabeza CQ; de las 10 filas leidas de la atencion F2; de las dos;
    argmax de la ultima fila de la cabeza CQ frente a m* (5000 ventanas fijas, como tiafix_mejora2.diag)."""
    from h1min_ga import auc
    T2.TP.recursos.limitar(); torch.set_num_threads(1)
    G, Y, M, pos, bloque, yp = M2.con_magnitud_general(MJ.datos_regla(1, 1.0))(PL.CONJ, PL.CUAL, PL.BB); evf = np.flatnonzero(bloque == PL.BB); ev = pos[evf]; yp = yp[evf]
    red = RedMSCQ(G.shape[1]); red.load_state_dict(torch.load(f[:-4] + '_pesos.pt')); red.eval(); at, cq = red.attn, red.cq; Z = np.load(f); base_iv = 'uniforme' if 'CQU' in os.path.basename(f) else None; cq.intervencion = base_iv
    pred = lambda idx: torch.cat([torch.sigmoid(red(M2._VENT(G, idx[j:j + 256]))) for j in range(0, len(idx), 256)]).numpy(); r = {'punto': os.path.basename(f)}
    with torch.no_grad():
        pe = pred(ev); r['dif_max_con_pe_guardada'] = float(np.abs(pe - Z['pe']).max()); r['auc_normal'] = auc(yp, pe)
        for iv in ('uniforme', 'permutada'):
            cq.intervencion = iv; r[f'auc_cq_{iv}'] = auc(yp, pred(ev)); cq.intervencion = base_iv
            at.filas_intervenidas, at.intervencion = 10, iv; r[f'auc_f2_k10_{iv}'] = auc(yp, pred(ev))
            cq.intervencion = iv; r[f'auc_ambas_{iv}'] = auc(yp, pred(ev)); cq.intervencion = base_iv; at.intervencion, at.filas_intervenidas = None, 1
        sub = np.sort(np.random.default_rng(20261977).choice(len(ev), 5000, replace=False)); lag = PL.LAG_MAX - M2.j_estrella(G, ev[sub]); A = []; cq.guardar = True
        for j in range(0, len(sub), 256): red(M2._VENT(G, ev[sub[j:j + 256]])); A.append(cq.a_guardada[:, :, -1, :].clone())
        cq.guardar = False
    A = torch.cat(A).numpy(); T = A.shape[-1]; ps = T - 1 - lag; n = np.arange(len(sub))
    r['cq_por_cabeza'] = [{'frac_argmax_en_mstar': float((A[:, h].argmax(-1) == ps).mean()), 'masa_media_en_mstar': float(A[n, h, ps].mean())} for h in range(A.shape[1])]
    fo = os.path.join(M2.DIRM2, 'DIAG_' + os.path.basename(f)[:-4] + '.json'); json.dump(r, open(fo + '.tmp', 'w'), indent=1); os.replace(fo + '.tmp', fo)
    print('DIAG_CQ', json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'control': control()
    elif a == 'entrenar': entrenar(int(sys.argv[2]), int(sys.argv[3]), len(sys.argv) > 4 and sys.argv[4] == 'uniforme')
    elif a == 'diag': diag(sys.argv[2])
    else: raise ValueError(a)
