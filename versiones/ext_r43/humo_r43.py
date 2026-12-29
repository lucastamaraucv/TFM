"""Pruebas de humo R43 (sin datos reales): A0 identica a A original; parametros; causalidad; reinicio de memoria; cada variante solo cambia lo previsto. Ejecutar con python -B -X utf8."""
import sys, json
sys.path.insert(0, 'C:/tscmp/ext_r43')
import torch
import variantes_r43 as V
import tia1s_modelo as TM
torch.set_num_threads(2)
esperado = {'A0': 11382, 'A1': 11382 - 320, 'A2': 11382, 'A7': 11382 + 32 * 32 + 32}
res = {}
torch.manual_seed(123); orig = TM.hacer_red(32, 10); torch.manual_seed(123); a0 = V.hacer_red('A0')
so, sa = orig.state_dict(), a0.state_dict(); assert so.keys() == sa.keys() and all(torch.equal(so[k], sa[k]) for k in so), 'A0 no coincide con A original'
res['A0_identica_a_A_original'] = True
x = torch.randn(4, 32, 10)
for v in V.VARIANTES:
    torch.manual_seed(123); r = V.hacer_red(v); n = V.parametros(r); assert n == esperado[v], (v, n, esperado[v]); r.eval()
    lg = r.todo(x)[0]; assert lg.shape == (4, 32) and torch.isfinite(lg).all()
    x2 = x.clone(); x2[:, 20:] = torch.randn(4, 12, 10); lg2 = r.todo(x2)[0]
    assert torch.allclose(lg[:, :20], lg2[:, :20], atol=1e-6), f'{v}: no causal'
    res[v] = {'parametros': n, 'causal': True}
    if v != 'A0':
        d = {k for k in r.state_dict() if k not in sa or r.state_dict()[k].shape != sa[k].shape}
        res[v]['claves_distintas_a_A0'] = sorted(d)
        for k in sa:
            if v == 'A1' and k == 'in_proj.weight': continue
            assert k in r.state_dict() and torch.equal(r.state_dict()[k], sa[k]), f'{v}: cambia {k}'
    # un paso de entrenamiento: gradientes finitos
    r.train(); lo = r.todo(x)[0][:, -1].sum(); lo.backward(); assert all(torch.isfinite(p.grad).all() for p in r.parameters() if p.grad is not None)
# A2: la entrada del readout principal ES la salida del bloque residual en la ultima posicion (sin promedio); A0: promedio de 10
cap = {}
def h_res(m, i, o): cap['out'] = o[2].mean(-1)
def h_ro(m, i, o): cap['ro'] = i[0]
torch.manual_seed(123); r2 = V.hacer_red('A2'); r2.eval(); r2.ts_res.register_forward_hook(h_res); r2.readout.register_forward_hook(h_ro); r2.todo(x)
assert torch.allclose(cap['ro'], cap['out'], atol=1e-6), 'A2: la lectura no recibe la salida de la ultima posicion'
torch.manual_seed(123); r0 = V.hacer_red('A0'); r0.eval(); r0.ts_res.register_forward_hook(h_res); r0.readout.register_forward_hook(h_ro); r0.todo(x)
assert not torch.allclose(cap['ro'], cap['out'], atol=1e-6) and torch.allclose(cap['ro'][:, 0], cap['out'][:, 0], atol=1e-6), 'A0: media de 10 mal formada'
res['A2_lectura_recibe_posicion_actual_y_A0_promedia'] = True
# reinicio de memoria en A7: ventana duplicada da el mismo logit que sola
torch.manual_seed(123); r = V.hacer_red('A7'); r.eval(); a = r.todo(x[:2])[0]; b = r.todo(torch.cat([x[:2], x[2:]]))[0][:2]; assert torch.allclose(a, b, atol=1e-5); res['A7_memoria_se_reinicia_por_ventana'] = True
# A2 solo usa la ultima posicion en la media (KR=1) -> coincide con A0 si readout se alimenta con out[:, t]; basta comprobar que difiere de A0 con los mismos pesos
torch.manual_seed(123); r2 = V.hacer_red('A2'); r2.load_state_dict(sa); r2.eval(); a0.eval(); assert not torch.allclose(r2.todo(x)[0], a0.todo(x)[0]); res['A2_difiere_de_A0_con_mismos_pesos'] = True
print(json.dumps(res, indent=1, ensure_ascii=False)); print('HUMO_OK')
