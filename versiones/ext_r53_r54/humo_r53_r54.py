"""Pruebas de humo R53/R54 (sin datos reales). Ejecutar con python -B -X utf8.
1) S0, Sp0, A0 del codigo nuevo identicos peso a peso a brazos.hacer_red / tia1s_modelo.hacer_red con la misma semilla.
2) S1 y Sp1: parametros 6 390 / 10 598; mismas claves que S0/Sp0; todos los pesos iguales salvo in_proj (10->32, sesgo 0).
3) RedEntradaLineal.todo equivale a la A1 auditada de R43: una A1 construida con la clase nueva (atencion F2) da los MISMOS logits que variantes_r43 'A1' con los mismos pesos.
4) Causalidad y gradientes finitos de S1 y Sp1; carga cruzada S0<->S1 rechazada.
5) perdida_ultima: solo cambia la mascara de las dos BCE (el resto de terminos es identico a perdida_mascara); invariante a las etiquetas interiores; gradientes finitos.
6) Tiempos relativos S1/S0 y Sp1/Sp0."""
import sys, json, time
sys.path[:0] = ['C:/tscmp/ext_r53_r54', 'C:/tscmp/ext_r43']
import torch, torch.nn.functional as F
import variantes_r53_r54 as V
import variantes_r43 as V43
import brazos as BZ
import tia1s_modelo as TM
import tiafix_atencion as TA
import tialif_2h as T2
import h1min_tia as HT
torch.set_num_threads(2); res = {}
eq = lambda a, b: a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
for nuevo, orig in (('S0', lambda: BZ.hacer_red('S')), ('Sp0', lambda: BZ.hacer_red('Sp')), ('A0', lambda: TM.hacer_red(32, 10)), ('AU', lambda: TM.hacer_red(32, 10))):
    torch.manual_seed(77); a = V.hacer_red(nuevo).state_dict(); torch.manual_seed(77); b = orig().state_dict()
    assert eq(a, b), nuevo; res[f'{nuevo}_identica_al_original'] = True
for v1, v0 in (('S1', 'S0'), ('Sp1', 'Sp0')):
    torch.manual_seed(77); r1 = V.hacer_red(v1); torch.manual_seed(77); r0 = V.hacer_red(v0); s1, s0 = r1.state_dict(), r0.state_dict()
    assert V.parametros(r1) == V.PARAMETROS[v1] and set(s1) == set(s0), v1
    dif = [k for k in s0 if not (s1[k].shape == s0[k].shape and torch.equal(s1[k], s0[k]))]
    assert 'in_proj.weight' in dif and set(dif) <= {'in_proj.weight', 'in_proj.bias'} and tuple(s1['in_proj.weight'].shape) == (32, 10) and torch.count_nonzero(s1['in_proj.bias']) == 0, (v1, dif)
    res[v1] = {'parametros': V.parametros(r1), 'solo_difiere_in_proj': True}
    x = torch.randn(6, 32, 10); x2 = x.clone(); x2[:, 20:] = torch.randn(6, 12, 10); r1.eval()
    with torch.no_grad(): l1, l2 = r1.todo(x)[0], r1.todo(x2)[0]
    assert torch.allclose(l1[:, :20], l2[:, :20], atol=1e-6); res[v1]['causal'] = True
    r1.train(); r1.zero_grad(); r1.todo(x)[0][:, -1].sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in r1.parameters() if p.grad is not None) and r1.in_proj.weight.grad.abs().sum() > 0; res[v1]['gradientes_finitos'] = True
    try: r0.load_state_dict(s1, strict=True); raise SystemExit(f'FALLO: carga cruzada {v1}->{v0} no fue rechazada')
    except RuntimeError as e:
        if 'size mismatch' not in str(e): raise
    res[v1]['carga_cruzada_rechazada'] = True
# 3) la clase nueva con atencion F2 reproduce la A1 auditada de R43
torch.manual_seed(5); a1 = V43.hacer_red('A1').eval()
nueva = V.RedEntradaLineal(10, T=32, enc_ln=True); nueva.attn = TA.AtencionFix(TA.CFG['F2'], T=32); nueva.in_proj = torch.nn.Linear(10, T2.DM)
nueva.load_state_dict(a1.state_dict(), strict=True); nueva.eval(); x = torch.randn(5, 32, 10)
with torch.no_grad(): d = (nueva.todo(x)[0] - a1.todo(x)[0]).abs().max().item()
assert d == 0.0, d; res['clase_nueva_igual_a_A1_de_R43_dif_max'] = d
# 5) perdida_ultima frente a perdida_mascara
torch.manual_seed(9); red = V.hacer_red('AU').train(); torch.manual_seed(10)
xb = torch.randn(16, 32, 10); yb = (torch.rand(16, 32) < 0.5).float(); mb = (torch.rand(16, 32) < 0.45).float(); mb[:, -1] = 1.0; wn, wp = 1.01, 0.99
red.eval()                                                                                     # sin dropout para comparar terminos con la misma pasada
with torch.no_grad():
    logit, la, _, cur, sch = red.todo(xb); T = logit.shape[1]
    def ce_con(w, z): return ((-(wp * yb * F.logsigmoid(z) + wn * (1 - yb) * F.logsigmoid(-z))) * w).sum() / w.sum().clamp(min=1e-8)
    w0 = torch.ones(T); w0[-1] = T2.LAST_W; w0 = (w0 / w0.mean())[None] * mb
    wu = torch.zeros_like(mb); wu[:, -1] = mb[:, -1]
    lm, lu = HT.perdida_mascara(red, xb, yb, mb, wn, wp, True), V.perdida_ultima(red, xb, yb, mb, wn, wp, True)
    resto_m = lm - (ce_con(w0, logit) + T2.L_ATT * ce_con(w0, la)); resto_u = lu - (ce_con(wu, logit) + T2.L_ATT * ce_con(wu, la))
    assert abs(float(resto_m - resto_u)) < 1e-6, (float(resto_m), float(resto_u)); res['perdida_ultima_solo_cambia_la_mascara'] = {'dif_resto': float(resto_m - resto_u)}
    yb2 = yb.clone(); yb2[:, :-1] = 1 - yb2[:, :-1]
    assert abs(float(V.perdida_ultima(red, xb, yb2, mb, wn, wp, True) - lu)) < 1e-7 and abs(float(HT.perdida_mascara(red, xb, yb2, mb, wn, wp, True) - lm)) > 1e-4
    res['perdida_ultima_invariante_a_etiquetas_interiores'] = True; res['perdida_mascara_si_cambia'] = True
red.train(); red.zero_grad(); V.perdida_ultima(red, xb, yb, mb, wn, wp, True).backward()
assert all(torch.isfinite(p.grad).all() for p in red.parameters() if p.grad is not None); res['AU_gradientes_finitos'] = True
# 6) tiempos relativos
xb = torch.randn(64, 32, 10); tiempos = {}
for nombre in ('S0', 'S1', 'Sp0', 'Sp1', 'S0', 'S1', 'Sp0', 'Sp1'):
    torch.manual_seed(1); r = V.hacer_red(nombre).train(); t = []
    for _ in range(4):
        t0 = time.time(); r.zero_grad(); r.todo(xb)[0][:, -1].sum().backward(); t.append(time.time() - t0)
    tiempos.setdefault(nombre, []).append(min(t[1:]))
res['razon_tiempo_S1_S0'] = round(min(tiempos['S1']) / min(tiempos['S0']), 2); res['razon_tiempo_Sp1_Sp0'] = round(min(tiempos['Sp1']) / min(tiempos['Sp0']), 2)
print(json.dumps(res, indent=1)); print('HUMO_R53_R54_OK')
