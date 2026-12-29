"""R43: comprueba la reproduccion de A0 (semilla 20261022) frente a la A original. Codigo 0 si cumple TODAS las comprobaciones del protocolo."""
import json, sys, torch
sys.path[:0] = ['C:/tscmp/ext_r43', 'C:/tscmp/src', 'C:/tscmp/codigo/cloud', 'C:/tscmp/codigo/web_monitor']
import variantes_r43 as V, tia1s_modelo as TM
o = json.load(open('C:/tscmp/out/todos/A_s20261022/FIN.json')); n = json.load(open('C:/tscmp/out/ext_r43/A0_s20261022/FIN.json'))
so = torch.load('C:/tscmp/out/todos/A_s20261022/pesos.pt', map_location='cpu'); sn = torch.load('C:/tscmp/out/ext_r43/A0_s20261022/pesos.pt', map_location='cpu')
estructura = so.keys() == sn.keys() and all(so[k].shape == sn[k].shape for k in so)
log_ok = 'IDENTIDAD_OK' in open('C:/tscmp/out/ext_r43/log_A0_s20261022_i1.txt', encoding='utf-8', errors='ignore').read() if __import__('os').path.exists('C:/tscmp/out/ext_r43/log_A0_s20261022_i1.txt') else False
a, b = V.hacer_red('A0'), TM.hacer_red(32, 10); a.load_state_dict(so); b.load_state_dict(so); a.eval(); b.eval(); torch.manual_seed(1); x = torch.randn(64, 32, 10)
with torch.no_grad(): logits_ok = bool(torch.allclose(a(x), b(x), rtol=0, atol=1e-6))
dA, dB = abs(n['auc_val_mejor'] - o['auc_val_mejor']), abs(n['bce_val_mejor'] - o['bce_val_mejor'])
comp = {'identidad_datos_en_el_log': log_ok, 'entrenada_con_14_hilos': n['hilos'] == 14, 'parametros_iguales': n['parametros'] == o['parametros'] == 11382, 'estructura_de_pesos_igual': estructura, 'logits_A0_igual_a_A_original': logits_ok, 'dAUC_<=0.001': dA <= 0.001, 'dBCE_<=0.002': dB <= 0.002}
ok = all(comp.values())
print(json.dumps({'original': {k: o[k] for k in ('epocas_hechas', 'mejor_epoca', 'auc_val_mejor', 'bce_val_mejor')}, 'reproduccion': {k: n[k] for k in ('epocas_hechas', 'mejor_epoca', 'auc_val_mejor', 'bce_val_mejor', 'hilos')}, 'dAUC': dA, 'dBCE': dB,
                  'comprobaciones': comp, 'REPRODUCCION': 'ACEPTADA' if ok else 'RECHAZADA'}, indent=1))
sys.exit(0 if ok else 1)
