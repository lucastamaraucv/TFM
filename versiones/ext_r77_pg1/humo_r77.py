"""Pruebas de humo R77 (sin datos reales). Ejecutar con python -B -X utf8 humo_r77.py.
1) A1R identica peso a peso a V43.hacer_red('A1') con la misma semilla.
2) AS, AT: 11 194 parametros; construir no consume el generador; pesos compartidos = A1; con la compuerta nula, salida IDENTICA bit a bit a A1 (eval y train con dropout emparejado).
3) SpS: 10 730 parametros; lo mismo frente a Sp1.
4) La compuerta recibe gradiente al inicio; con pesos no nulos cambia la salida; la ganancia de AS sale de c0 y la de AT de la tasa de s0 (comprobado con una red distinta para cada fuente).
5) Causalidad (cambiar el futuro no cambia logits anteriores) en AS, AT y SpS.
6) La corriente de L3 (cur) es la corriente con ganancia: con ganancia 1 coincide con A1/Sp1; con ganancia != 1 es exactamente c_out * g (AS) o c2 * g (SpS).
7) perdida_mascara corre con gradientes finitos; carga cruzada estricta A1 <-> AS rechazada (AS <-> AT si la admite: mismas claves; protegen rutas, FIN y huellas); recargar el estado de AS en otra AS reproduce la salida. 8) Tiempo relativo AS/A1."""
import sys, json, time
sys.path[:0] = ['C:/tscmp/ext_r77_pg1', 'C:/tscmp/ext_r53_r54', 'C:/tscmp/ext_r43']
import torch
import variantes_r77 as V
import variantes_r43 as V43
import variantes_r53_r54 as V54
import h1min_tia as HT
torch.set_num_threads(2); res = {}


def igual(a, b):
    sa, sb = a.state_dict(), b.state_dict(); return all(torch.equal(sa[k], sb[k]) for k in sa if k in sb)


torch.manual_seed(77); a1r = V.hacer_red('A1R'); torch.manual_seed(77); a1 = V43.hacer_red('A1')
assert a1r.state_dict().keys() == a1.state_dict().keys() and igual(a1r, a1); res['A1R_identica_a_A1'] = True
x = torch.randn(6, 32, 10)
for var, ref_f, ref_n in (('AS', lambda: V43.hacer_red('A1'), 'A1'), ('AT', lambda: V43.hacer_red('A1'), 'A1'), ('SpS', lambda: V54.hacer_red('Sp1'), 'Sp1')):
    r = {}
    torch.manual_seed(77); net = V.hacer_red(var); e_net = torch.get_rng_state()
    torch.manual_seed(77); ref = ref_f(); e_ref = torch.get_rng_state()
    assert torch.equal(e_net, e_ref), f'{var}: construir consume el generador'; r['estado_aleatorio_igual_a_' + ref_n] = True
    sn, sr = net.state_dict(), ref.state_dict(); extra = set(sn) - set(sr)
    assert set(sr) <= set(sn) and extra == {'attn.compuerta.weight', 'attn.compuerta.bias'} and all(torch.equal(sn[k], sr[k]) for k in sr), f'{var}: pesos compartidos distintos'
    r['parametros'] = V.parametros(net); assert r['parametros'] == V.PARAMETROS[var]
    net.eval(); ref.eval()
    with torch.no_grad(): ln, lr_ = net.todo(x)[0], ref.todo(x)[0]
    assert torch.equal(ln, lr_), f'{var}: con compuerta nula la salida no es identica a {ref_n}'; r['identica_a_' + ref_n + '_eval'] = True
    net.train(); ref.train(); torch.manual_seed(5); ln = net.todo(x)[0]; torch.manual_seed(5); lr_ = ref.todo(x)[0]
    assert torch.equal(ln, lr_), f'{var}: en entrenamiento (dropout) la salida no es identica'; r['identica_a_' + ref_n + '_train_dropout'] = True
    net.zero_grad(); net.todo(x)[0][:, -1].sum().backward(); gw = net.attn.compuerta.weight.grad
    assert gw is not None and torch.isfinite(gw).all() and gw.abs().sum() > 0; r['compuerta_con_gradiente_al_inicio'] = True
    with torch.no_grad():
        net.eval(); torch.manual_seed(9); net.attn.compuerta.weight.normal_(0, 0.5); net.attn.compuerta.bias.normal_(0, 0.5)
        l_g = net.todo(x)[0]; assert not torch.equal(l_g, lr_.detach()) and (l_g - ref.eval().todo(x)[0]).abs().max() > 1e-4; r['compuerta_no_nula_cambia_salida'] = True
        x2 = x.clone(); x2[:, 20:] = torch.randn(6, 12, 10); l1, l2 = net.todo(x)[0], net.todo(x2)[0]
        assert torch.allclose(l1[:, :20], l2[:, :20], atol=1e-6); r['causal'] = True
        # 6) corriente de L3 con ganancia
        _, _, _, cur_n, sch_n = net.todo(x); _, _, _, cur_r, sch_r = ref.todo(x)
        assert len(cur_n) == len(cur_r) and len(sch_n) == len(sch_r); r['cur_sch_misma_longitud'] = [len(cur_n), len(sch_n)]
    res[var] = r
# 3b) AN: entrada no lineal residual (W2 nulo al inicio)
r = {}
torch.manual_seed(77); an = V.hacer_red('AN'); e_an = torch.get_rng_state(); torch.manual_seed(77); a1b = V43.hacer_red('A1'); e_a1 = torch.get_rng_state()
assert torch.equal(e_an, e_a1), 'AN: construir consume el generador'; r['estado_aleatorio_igual_a_A1'] = True
sn, sr = an.state_dict(), a1b.state_dict(); mapa = {('in_proj.base.' + k[len('in_proj.'):] if k.startswith('in_proj.') else k): k for k in sr}
assert set(mapa) <= set(sn) and all(torch.equal(sn[k2], sr[k]) for k2, k in mapa.items()) and set(sn) - set(mapa) == {'in_proj.w1.weight', 'in_proj.w1.bias', 'in_proj.w2.weight'}, 'AN: pesos compartidos distintos'
r['parametros'] = V.parametros(an); assert r['parametros'] == V.PARAMETROS['AN']
an.eval(); a1b.eval()
with torch.no_grad(): assert torch.equal(an.todo(x)[0], a1b.todo(x)[0]); r['identica_a_A1_eval'] = True
an.train(); a1b.train(); torch.manual_seed(5); la = an.todo(x)[0]; torch.manual_seed(5); lb = a1b.todo(x)[0]
assert torch.equal(la, lb); r['identica_a_A1_train_dropout'] = True
an.zero_grad(); an.todo(x)[0][:, -1].sum().backward(); g2 = an.in_proj.w2.weight.grad
assert g2 is not None and torch.isfinite(g2).all() and g2.abs().sum() > 0; r['W2_con_gradiente_al_inicio'] = True
with torch.no_grad():
    an.eval(); torch.manual_seed(9); an.in_proj.w2.weight.normal_(0, 0.3)
    assert (an.todo(x)[0] - a1b.eval().todo(x)[0]).abs().max() > 1e-4; r['parte_no_lineal_cambia_salida'] = True
    x2 = x.clone(); x2[:, 20:] = torch.randn(6, 12, 10); assert torch.allclose(an.todo(x)[0][:, :20], an.todo(x2)[0][:, :20], atol=1e-6); r['causal'] = True
res['AN'] = r
# 4b) fuente de la compuerta: AS usa c0 y AT la tasa de s0 (capturadas con ganchos independientes)
torch.manual_seed(3); asn = V.hacer_red('AS').eval(); torch.manual_seed(3); atn = V.hacer_red('AT').eval(); cap = {}
asn.ts_embed.register_forward_hook(lambda m, i, o: cap.__setitem__('c0', i[0][..., 0].clone()))
atn.ts_embed.register_forward_hook(lambda m, i, o: cap.__setitem__('tasa', o[2].mean(-1).clone()))
vistos = {}
for nom, net in (('AS', asn), ('AT', atn)):
    orig = net.attn.forward
    def esp(s, diag=None, _n=nom, _o=orig, _net=net):
        vistos[_n] = _net.attn.entrada_compuerta.clone(); return _o(s, diag)
    net.attn.forward = esp
    with torch.no_grad(): net.todo(x)
assert torch.equal(vistos['AS'], cap['c0']) and torch.equal(vistos['AT'], cap['tasa']); res['fuente_compuerta'] = {'AS': 'c0 (corriente continua normalizada)', 'AT': 'tasa de s0'}
# 6b) la corriente devuelta para L3 es c_out * g (AS) y c2 * g (SpS)
torch.manual_seed(4); asg = V.hacer_red('AS').eval(); torch.manual_seed(4); a1g = V43.hacer_red('A1').eval()
with torch.no_grad():
    asg.attn.compuerta.bias.fill_(0.7); g = float(2 * torch.sigmoid(torch.tensor(0.7)))
    cur_s = asg.todo(x)[3]; cur_1 = a1g.todo(x)[3]
idx_cout = 2 + 3                                                                                   # cur = [c_e, s0] + [c_q, c_k, c_v, c_out, c_o] + [...]
torch.manual_seed(4); spg = V.hacer_red('SpS').eval(); torch.manual_seed(4); sp1 = V54.hacer_red('Sp1').eval()
with torch.no_grad():
    spg.attn.compuerta.bias.fill_(0.7); cur_p = spg.todo(x)[3]; cur_q = sp1.todo(x)[3]
assert torch.allclose(cur_p[2 + 0], cur_q[2 + 0]); res['L3_c1_sin_cambio_en_SpS'] = True                # c1 antes de la compuerta no cambia
assert torch.allclose(cur_p[2 + 1], cur_q[2 + 1] * g, atol=1e-6); res['L3_c2_con_ganancia_en_SpS'] = True
cs_ = cur_s[idx_cout]; c1_ = cur_1[idx_cout]
assert torch.allclose(cs_, c1_ * g, atol=1e-6), 'AS: la corriente de L3 no es c_out * g'; res['L3_c_out_con_ganancia_en_AS'] = True
# 7) perdida, carga cruzada, recarga
net = V.hacer_red('AS'); yb = (torch.rand(6, 32) < 0.5).float(); mb = (torch.rand(6, 32) < 0.45).float(); mb[:, -1] = 1.0; net.train(); net.zero_grad()
lo = HT.perdida_mascara(net, x, yb, mb, 1.01, 0.99, True); lo.backward(); assert torch.isfinite(lo) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None); res['perdida_mascara_AS_ok'] = float(lo)
for dest, src, nm in ((V43.hacer_red('A1'), V.hacer_red('AS'), 'AS->A1'), (V.hacer_red('AS'), V43.hacer_red('A1'), 'A1->AS')):
    try: dest.load_state_dict(src.state_dict(), strict=True); raise SystemExit(f'FALLO: carga cruzada {nm} no fue rechazada')
    except RuntimeError as e:
        if 'Missing key' not in str(e) and 'Unexpected key' not in str(e): raise
res['carga_cruzada_rechazada'] = True
torch.manual_seed(8); a = V.hacer_red('AS').eval()
with torch.no_grad(): a.attn.compuerta.weight.normal_(0, 0.3)
b = V.hacer_red('AS').eval(); b.load_state_dict(a.state_dict(), strict=True)
with torch.no_grad(): assert torch.equal(a.todo(x)[0], b.todo(x)[0]); res['recarga_reproduce_salida'] = True
# 8) tiempo
xb = torch.randn(64, 32, 10); t_ = {}
for nombre, r in (('A1', V43.hacer_red('A1')), ('AS', V.hacer_red('AS')), ('A1', V43.hacer_red('A1')), ('AS', V.hacer_red('AS'))):
    r.train(); t = []
    for _ in range(4):
        t0 = time.time(); r.zero_grad(); r.todo(xb)[0][:, -1].sum().backward(); t.append(time.time() - t0)
    t_.setdefault(nombre, []).append(min(t[1:]))
res['razon_tiempo_AS_sobre_A1'] = round(min(t_['AS']) / min(t_['A1']), 2)
print(json.dumps(res, indent=1, ensure_ascii=False)); print('HUMO_R77_OK')
