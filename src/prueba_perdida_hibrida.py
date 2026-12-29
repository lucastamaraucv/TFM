"""Comprobacion discriminante de perdida_hibrida con las penalizaciones ACTIVAS (CMAX bajo, MIN_PS alto) y entradas aleatorias; no usa datos. Extrae la funcion del script sellado."""
import sys, ast, json
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np, torch, torch.nn.functional as F
import tialif_2h as T2, brazos as BZ, h1min_tia as HT
src = open('C:/tscmp/src/hibrido_ventana_larga.py', encoding='utf-8').read(); tree = ast.parse(src); T = 32
ns = {'torch': torch, 'F': F, 'T2': T2, 'T': T}
for n in tree.body:
    if (isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'EJE_T_CUR') or (isinstance(n, ast.FunctionDef) and n.name == 'perdida_hibrida'): exec(compile(ast.Module([n], []), 'x', 'exec'), ns)
ph = ns['perdida_hibrida']; torch.manual_seed(0); r = {}
T2.CMAX = 0.05; T2.MIN_PS = 0.45                                         # penalizaciones activas
for K in (0, 60):
    TT = K + T; red = BZ.hacer_red('A', TT, 12); red.eval(); x = torch.randn(8, TT, 12); yb = (torch.rand(8, TT) > 0.5).float(); mb = torch.ones(8, TT); mb[:, :K] = 0; yb[:, :K] = 0
    with torch.no_grad(): a = float(HT.perdida_mascara(red, x, yb, mb, 1.0, 1.0, True)); b = float(ph(red, x, yb, mb, 1.0, 1.0))
    r[f'T{TT}'] = {'HT_perdida_mascara': a, 'perdida_hibrida': b, 'dif_abs': abs(a - b)}
print(json.dumps(r, indent=1)); json.dump(r, open('C:/tscmp/out/hibrido5h/prueba_perdida_hibrida_penalizaciones_activas.json', 'w'), indent=1)
assert r['T32']['dif_abs'] <= 1e-7 and r['T92']['dif_abs'] > 1e-6
