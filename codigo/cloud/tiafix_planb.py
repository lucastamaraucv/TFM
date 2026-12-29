"""Plan B, candidata G (BORRADOR para revisión r328; NO entrenar antes de su aprobación): ENTRADA POR CUANTILES para TIA-LIF-MS.
Hipótesis (plans/PLAN_B_TIALIFMS_BTC_2026_10_20.md §2b): el codificador ve [sigmoid(x), sigmoid(−x)] y aplasta los extremos, y su TS-LIF con
corriente constante en TS = 6 micro-pasos cuantiza la tasa; los árboles (ExtraTrees) solo usan el ORDEN de cada rasgo. Dar a la red cada rasgo
como su cuantil empírico (ajustado SOLO con las filas de entrenamiento, bloque < bb) le da la misma invariancia a transformaciones monótonas.
- `con_cuantiles(datos)`: envoltorio de `datos(conjunto, cual, bb)` (como tiafix_mejora2.con_magnitud_general): para cada columna de G, F_j =
  distribución empírica de G[tr, j] (tr = posiciones con bloque < bb); G'[:, j] = Φ⁻¹(clip((rango medio en tr) / (n_tr + 1), 1/(n_tr+1), 1 − 1/(n_tr+1))).
  Sustituye las columnas (misma dimensión, misma red); NaN se mantienen.
- Un solo cambio frente a MS/MS_SIN: la entrada. Sus brazos: MS-Q y MS_SIN-Q (mismas semillas, mismos bloques). El rival MLP tabular recibiría la
  MISMA transformación para que la comparación sea justa (r326).
Uso: python tiafix_planb.py control"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import numpy as np
from scipy.stats import norm


def cuantiles_ajuste(A_tr):
    """Devuelve una función que transforma valores nuevos con la ECDF de A_tr (una columna), sin mirar más filas que las de entrenamiento."""
    s = np.sort(A_tr[np.isfinite(A_tr)]); n = len(s)
    def f(v):
        out = np.full(v.shape, np.nan); ok = np.isfinite(v)
        izq = np.searchsorted(s, v[ok], 'left'); der = np.searchsorted(s, v[ok], 'right')            # rango medio (empates)
        u = np.clip(((izq + der) / 2.0 + 0.5) / (n + 1), 1.0 / (n + 1), 1.0 - 1.0 / (n + 1)); out[ok] = norm.ppf(u); return out
    return f


def con_cuantiles(datos):
    def d(conjunto, cual, bb):
        G, Y, M, pos, bloque, y = datos(conjunto, cual, bb); tr = pos[bloque < bb]; Gq = np.empty_like(G)
        for j in range(G.shape[1]): Gq[:, j] = cuantiles_ajuste(G[tr, j].astype(np.float64))(G[:, j].astype(np.float64)).astype(G.dtype)
        return Gq, Y, M, pos, bloque, y
    return d


# ----------------------------------------------------------------------------------------------- candidata H: codificador SIN saturar
class InProjH:
    """Sustituye a red.in_proj (Linear(2C, DM) sobre [sigmoid(x), sigmoid(−x)]) por in_proj(s_in) + W_x·x, con W_x = 0 al inicio (sin sesgo):
    la red empieza IDÉNTICA a MS con la misma semilla y el entrenamiento decide cuánto usa la magnitud sin saturar (plan B §2c, candidata H).
    x se toma de la entrada de `todo` (la red la guarda en red._x_h justo antes)."""
    pass


def hacer_red_H(variante, C):
    """MS-H o MS_SIN-H: la red de tiafix_real.hacer_red con el envoltorio de la candidata H. No cambia el consumo del generador aleatorio
    (W_x se inicia a cero), así que el resto de pesos iniciales son los de MS con la misma semilla."""
    import torch, torch.nn as nn
    import tiafix_real as TR
    red = TR.hacer_red(variante, C); base = red.in_proj

    class _InProj(nn.Module):
        def __init__(self, base, C, dm):
            super().__init__(); self.base = base; self.wx = nn.Linear(C, dm, bias=False); nn.init.zeros_(self.wx.weight); self.dueno = None
        def forward(self, s_in): return self.base(s_in) + self.wx(self.dueno[0]._x_h)

    red.in_proj = _InProj(base, C, base.out_features); red.in_proj.dueno = [red]                     # lista: evita registrar la red como submódulo
    todo0 = red.todo
    def todo(x): red._x_h = x; return todo0(x)
    red.todo = todo
    return red


def hacer_red_Hp(variante, C):
    """Candidata H′ (plan B §2e, tras la tercera tanda del rival: AÑADIR z al par saturado empeora; mejor SUSTITUIR): la entrada de in_proj pasa
    de [sigmoid(x), sigmoid(−x)] a [ReLU(x), ReLU(−x)] (misma dimensión 2C, mismo in_proj y mismos pesos iniciales con la misma semilla; sin
    saturar). x = la entrada de `todo` (rasgos estandarizados). Es un cambio de entrada: la red NO empieza igual que MS (a diferencia de H)."""
    import torch, torch.nn as nn, torch.nn.functional as F
    import tiafix_real as TR
    red = TR.hacer_red(variante, C); base = red.in_proj

    class _InProjHp(nn.Module):
        def __init__(self, base):
            super().__init__(); self.base = base; self.dueno = None
        def forward(self, s_in):
            x = self.dueno[0]._x_h; return self.base(torch.cat([F.relu(x), F.relu(-x)], -1))

    red.in_proj = _InProjHp(base); red.in_proj.dueno = [red]
    todo0 = red.todo
    def todo(x): red._x_h = x; return todo0(x)
    red.todo = todo
    return red


def control_Hp():
    """(1) in_proj de H′ = Linear original aplicado a [ReLU(x), ReLU(−x)] (comprobado a mano); (2) mismos pesos iniciales que MS con la misma
    semilla; (3) la salida de todo es finita y los pesos de in_proj reciben gradiente; en MS y MS_SIN."""
    import torch, torch.nn.functional as F
    import tiafix_real as TR, h1min_tia as HT
    for v in ('MS', 'MS_SIN'):
        torch.manual_seed(7); r0 = TR.hacer_red(v, 16); torch.manual_seed(7); r1 = hacer_red_Hp(v, 16)
        assert all(torch.equal(a, b) for (ka, a), (kb, b) in zip(r0.state_dict().items(), r1.state_dict().items())), f'{v}-H′: pesos iniciales distintos'
        x = torch.randn(3, HT.T_MIN, 16); r1._x_h = x
        assert torch.equal(r1.in_proj(None), r0.in_proj(torch.cat([F.relu(x), F.relu(-x)], -1))), f'{v}-H′: in_proj mal'
        r1.train(); o = r1.todo(x)[0]; assert torch.isfinite(o).all(); o[:, -1].pow(2).mean().backward()
        assert float(r1.in_proj.base.weight.grad.abs().sum()) > 0, f'{v}-H′ sin gradiente en in_proj'
    print("CONTROL_PLANB_Hp_OK: H′ usa [ReLU(x), ReLU(−x)] con el in_proj original, mismos pesos iniciales que MS/MS_SIN, salida finita y gradiente", flush=True)


def hacer_red_J(variante, C):
    """Candidata J (plan B §2f): Q y K de la atención F2 desde la CORRIENTE continua del codificador (c_e, salida LayerNorm repetida en los TS
    micro-pasos) en lugar de las espigas s0; V sigue saliendo de s0. Usa la opción YA existente RedTIAFix(qk='corriente') (Fase B, F4). Con
    MS_SIN no hay atención: su brazo pareado es el MS_SIN de siempre. Mismos módulos y orden de creación que MS → mismos pesos iniciales."""
    import tiafix_atencion as TA, tiafix_real as TR, h1min_tia as HT
    if variante == 'MS_SIN': return TR.hacer_red('MS_SIN', C)
    red = TA.RedTIAFix(C, T=HT.T_MIN, enc_ln=True, qk='corriente'); red.attn = TA.AtencionFix(TA.CFG['F2'], T=HT.T_MIN); return red


def control_J():
    """(1) mismos pesos iniciales que MS con la misma semilla; (2) la atención recibe c_e como qk_entrada; (3) con qk_entrada = None la salida
    sería la de MS (se comprueba quitando la opción a mano); (4) salida finita y gradiente en w_q/w_k."""
    import torch
    import tiafix_real as TR, h1min_tia as HT
    torch.manual_seed(7); r0 = TR.hacer_red('MS', 16); torch.manual_seed(7); r1 = hacer_red_J('MS', 16); r0.eval(); r1.eval()
    assert all(torch.equal(a, b) for (ka, a), (kb, b) in zip(r0.state_dict().items(), r1.state_dict().items())), 'J: pesos iniciales distintos de MS'
    x = torch.randn(3, HT.T_MIN, 16)
    with torch.no_grad():
        oJ = r1.todo(x)[0]; assert r1.attn.qk_entrada is not None and r1.attn.qk_entrada.shape[-1] > 0, 'J: la atención no recibe la corriente'
        r1.qk = 's0'; r1.attn.qk_entrada = None; oS = r1.todo(x)[0]; o0 = r0.todo(x)[0]; r1.qk = 'corriente'
    assert torch.equal(oS, o0), 'J sin la opción no reproduce MS'
    assert not torch.equal(oJ, o0), 'J no cambia nada (la corriente no llega a Q/K)'
    r1.train(); o = r1.todo(x)[0]; assert torch.isfinite(o).all(); o[:, -1].pow(2).mean().backward()
    assert any(float(p.grad.abs().sum()) > 0 for n, p in r1.named_parameters() if ('w_q' in n or 'w_k' in n) and p.grad is not None), 'J: sin gradiente en w_q/w_k'
    print('CONTROL_PLANB_J_OK: mismos pesos iniciales que MS; Q/K reciben la corriente; sin la opción = MS bit a bit; gradiente en w_q/w_k', flush=True)


def hacer_red_K(variante, C, H=2):
    """Candidata K (plan B §2f): la MISMA red MS con H cabezas de d_k = DM/H en la atención F2 (H = 2 → d_k = 16; MS tiene 4 × 8). D2: cada
    cabeza de V-ULT elige ≈ su techo lineal por cabeza y el 0,62 solo aparece al concatenar cabezas → más información por cabeza. La salida
    multi-cabeza sigue siendo H·d_k = DM = 32, así que nada fuera de la atención cambia. AtencionVar no pasa H a AtencionTIA (usa su valor por
    defecto NH = 4), por eso se cambia SOLO durante la construcción el valor por defecto de H en AtencionTIA.__init__ y se restaura (try/finally).
    MS_SIN no tiene atención: su brazo pareado es el MS_SIN de siempre."""
    import tialif_2h as T2, tiafix_atencion as TA, tiafix_real as TR, h1min_tia as HT
    if variante == 'MS_SIN': return TR.hacer_red('MS_SIN', C)
    red = TA.RedTIAFix(C, T=HT.T_MIN, enc_ln=True); ini = T2.AtencionTIA.__init__; orig = ini.__defaults__
    assert orig[1] == T2.NH and T2.DM % int(H) == 0, (orig, H)
    try:
        ini.__defaults__ = (orig[0], int(H)) + orig[2:]; red.attn = TA.AtencionFix(TA.CFG['F2'], T=HT.T_MIN)
    finally:
        ini.__defaults__ = orig
    assert red.attn.H == int(H) and red.attn.dk == T2.DM // int(H); return red


def control_K():
    """(1) con H = 4 el envoltorio reproduce MS bit a bit (pesos iniciales y salida) → el truco de construcción no cambia nada más; (2) con H = 2:
    d_k = 16, todo lo que no es atención idéntico a MS con la misma semilla, salida de la misma forma y finita; (3) gradiente en las 2 cabezas
    (w_q, w_k, w_v); (4) el valor por defecto de AtencionTIA queda restaurado (una MS nueva vuelve a tener 4 cabezas)."""
    import torch
    import tialif_2h as T2, tiafix_real as TR, h1min_tia as HT
    x = torch.randn(3, HT.T_MIN, 16)
    torch.manual_seed(7); r0 = TR.hacer_red('MS', 16); torch.manual_seed(7); r4 = hacer_red_K('MS', 16, H=4); r0.eval(); r4.eval()
    assert all(ka == kb and torch.equal(a, b) for (ka, a), (kb, b) in zip(r0.state_dict().items(), r4.state_dict().items())), 'K(H=4) != MS'
    with torch.no_grad(): assert torch.equal(r0.todo(x)[0], r4.todo(x)[0]), 'K(H=4): salida distinta de MS'
    torch.manual_seed(7); r2 = hacer_red_K('MS', 16, H=2); r2.eval()
    s0, s2 = r0.state_dict(), r2.state_dict()
    assert r2.attn.H == 2 and r2.attn.dk == 16 and len(r2.attn.w_q) == 2 and r2.attn.w_q[0].out_features == 16, 'K: forma de las cabezas'
    assert all(torch.equal(s0[k], s2[k]) for k in s0 if not k.startswith('attn.')), 'K: algo fuera de la atención cambió'
    with torch.no_grad(): o2 = r2.todo(x)[0]
    assert o2.shape == r0.todo(x)[0].shape and torch.isfinite(o2).all(), 'K: salida'
    r2.train(); r2.todo(x)[0][:, -1].pow(2).mean().backward()
    for nom in ('w_q', 'w_k', 'w_v'):
        for h in range(2): g = getattr(r2.attn, nom)[h].weight.grad; assert g is not None and float(g.abs().sum()) > 0, f'K: sin gradiente en {nom}[{h}]'
    assert T2.AtencionTIA.__init__.__defaults__[1] == T2.NH and TR.hacer_red('MS', 16).attn.H == T2.NH, 'K: valor por defecto no restaurado'
    n0, n2 = sum(p.numel() for p in r0.parameters()), sum(p.numel() for p in r2.parameters())
    print(f'CONTROL_PLANB_K_OK: H=4 reproduce MS bit a bit; H=2 (d_k=16) cambia solo la atención, salida finita, gradiente en las 2 cabezas, '
          f'valor por defecto restaurado; parámetros MS {n0}, K {n2}', flush=True)


def control_H():
    """(1) al inicio MS-H == MS bit a bit (todo completo) con la misma semilla; (2) W_x recibe gradiente; (3) lo mismo para MS_SIN-H."""
    import torch
    sys.path.insert(0, AQUI)
    import tiafix_real as TR, h1min_tia as HT
    for v in ('MS', 'MS_SIN'):
        torch.manual_seed(7); r0 = TR.hacer_red(v, 16); torch.manual_seed(7); r1 = hacer_red_H(v, 16); r0.eval(); r1.eval()
        x = torch.randn(3, HT.T_MIN, 16)
        with torch.no_grad(): o0, o1 = r0.todo(x), r1.todo(x)
        assert torch.equal(o0[0], o1[0]) and torch.equal(o0[1], o1[1]), f'{v}-H no empieza igual que {v}'
        r1.train(); l = r1.todo(x)[0][:, -1].pow(2).mean(); l.backward()
        assert r1.in_proj.wx.weight.grad is not None and float(r1.in_proj.wx.weight.grad.abs().sum()) > 0, f'W_x de {v}-H sin gradiente'
    print('CONTROL_PLANB_H_OK: MS-H y MS_SIN-H empiezan iguales a MS y MS_SIN (bit a bit) y W_x recibe gradiente', flush=True)


def control():
    """(1) monótona no decreciente; (2) solo depende del entrenamiento: cambiar filas de evaluación no cambia la transformación de las demás;
    (3) colas: valores fuera del rango de entrenamiento quedan acotados (no infinitos); (4) misma forma y NaN preservados."""
    rng = np.random.default_rng(0); n = 5000; G = rng.standard_t(2, (n, 3)).astype(np.float32); G[10, 1] = np.nan
    pos = np.arange(100, 100 + n); bloque = np.r_[np.zeros(4000, int), np.full(1000, 3)]
    base = lambda c, q, b: (G, None, None, pos, bloque, None)
    Gq = con_cuantiles(base)('D', 'F1', 3)[0]
    for j in range(3):
        o = np.argsort(G[:, j]); v = Gq[o, j]; v = v[np.isfinite(v)]; assert (np.diff(v) >= -1e-6).all(), 'no monótona'
    G2 = G.copy(); G2[4500:, 0] *= 100.0                                                             # tocar SOLO filas de evaluación (bloque 3)
    Gq2 = con_cuantiles(lambda c, q, b: (G2, None, None, pos, bloque, None))('D', 'F1', 3)[0]
    assert np.array_equal(Gq2[:4500, 0], Gq[:4500, 0]), 'la transformación depende de filas de evaluación'
    assert np.isfinite(Gq2[np.isfinite(G2)]).all() and np.abs(Gq2[np.isfinite(Gq2)]).max() < 4.0, 'colas no acotadas'
    assert Gq.shape == G.shape and np.isnan(Gq[10, 1]), 'forma o NaN'
    print('CONTROL_PLANB_G_OK: monótona, solo entrenamiento, colas acotadas (|z| < 4), forma y NaN preservados', flush=True)


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'control': control()
    elif a == 'control_H': control_H()
    elif a == 'control_Hp': control_Hp()
    elif a == 'control_J': control_J()
    elif a == 'control_K': control_K()
    else: raise SystemExit('BLOQUEADO: entrenar las candidatas G o H requiere la auditoría de revisión (plan B)')
