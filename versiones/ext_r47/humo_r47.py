"""Pruebas de humo R47 (sin datos reales): A3 = A con lectura ponderada. Con logits 0 debe dar EXACTAMENTE los mismos logits que A0 con los mismos pesos; 11 392 parametros; causal; gradientes finitos (incluido w_lect);
el resto de pesos coincide con A0 con la misma semilla; los pesos se concentran si se fuerzan; carga cruzada A0<->A3 con strict rechazada; paso de entrenamiento con tiempos relativos. Ejecutar con python -B -X utf8."""
import sys, json, time
sys.path[:0] = ['C:/tscmp/ext_r47', 'C:/tscmp/ext_r43']
import torch
import variantes_r47 as V
import tia1s_modelo as TM
torch.set_num_threads(2); res = {}
torch.manual_seed(123); orig = TM.hacer_red(32, 10); torch.manual_seed(123); a0 = V.hacer_red('A0'); torch.manual_seed(123); a3 = V.hacer_red('A3')
so, s0, s3 = orig.state_dict(), a0.state_dict(), a3.state_dict()
assert so.keys() == s0.keys() and all(torch.equal(so[k], s0[k]) for k in so); res['A0_identica_a_A_original'] = True
assert V.parametros(a3) == 11392 and set(s3) - set(s0) == {'w_lect'} and all(torch.equal(s3[k], s0[k]) for k in s0); res['A3'] = {'parametros': 11392, 'unica_clave_nueva': 'w_lect', 'resto_de_pesos_identico_a_A0': True}
x = torch.randn(8, 32, 10); a0.eval(); a3.eval()
with torch.no_grad(): d = (a0.todo(x)[0] - a3.todo(x)[0]).abs().max().item()
assert d < 1e-6, d; res['A3']['dif_max_logits_vs_A0_con_logits_cero'] = d                       # incluye las primeras 9 posiciones (ventana parcial)
x2 = x.clone(); x2[:, 20:] = torch.randn(8, 12, 10)
with torch.no_grad(): l1, l2 = a3.todo(x)[0], a3.todo(x2)[0]
assert torch.allclose(l1[:, :20], l2[:, :20], atol=1e-6); res['A3']['causal'] = True
a3.train(); a3.zero_grad(); a3.todo(x)[0][:, -1].sum().backward()
assert all(torch.isfinite(p.grad).all() for p in a3.parameters() if p.grad is not None) and a3.w_lect.grad is not None and a3.w_lect.grad.abs().sum() > 0; res['A3']['gradientes_finitos_y_w_lect_con_gradiente'] = True
# forzar los pesos hacia la ultima posicion: la lectura debe acercarse a A2 (KR=1)
import variantes_r43 as V43
torch.manual_seed(123); a2 = V43.hacer_red('A2'); a2.load_state_dict({k: v for k, v in s0.items()}); a2.eval(); a3.eval()
with torch.no_grad():
    a3.w_lect.copy_(torch.tensor([60.0] + [0.0] * 9)); d2 = (a2.todo(x)[0][:, 9:] - a3.todo(x)[0][:, 9:]).abs().max().item()
assert d2 < 1e-4, d2; res['A3']['con_peso_extremo_en_la_ultima_posicion_se_acerca_a_A2_dif_max'] = d2
with torch.no_grad(): a3.w_lect.zero_()
# carga cruzada negativa
for dest, orig_, nm in ((a3, a0, 'A0->A3'), (a0, a3, 'A3->A0')):
    try: dest.load_state_dict(orig_.state_dict(), strict=True); raise SystemExit(f'FALLO: carga cruzada {nm} no fue rechazada')
    except RuntimeError as e:
        if 'Missing key' not in str(e) and 'Unexpected key' not in str(e): raise
res['carga_cruzada_rechazada'] = True
xb = torch.randn(64, 32, 10); tiempos = {}
for nombre, r in (('A0', a0), ('A3', a3), ('A0', a0), ('A3', a3)):
    r.train(); t = []
    for _ in range(4):
        t0 = time.time(); r.zero_grad(); r.todo(xb)[0][:, -1].sum().backward(); t.append(time.time() - t0)
    tiempos.setdefault(nombre, []).append(min(t[1:]))
res['razon_tiempo_A3_sobre_A0'] = round(min(tiempos['A3']) / min(tiempos['A0']), 2)
print(json.dumps(res, indent=1)); print('HUMO_R47_OK')
