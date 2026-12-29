"""Verifica contra los datos y el codigo reales los hechos que afirma el documento para el tutor (solo lectura; no entrena ni puntua prueba)."""
import sys, os, json, glob
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np
import brazos as BZ
import tia1s_modelo as TM
cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8'))
P = {**TM.DEFECTO, **cfg['parametros']}; T = int(P['T'])
print('T =', T, '| parametros de config relevantes:', {k: P[k] for k in ('T', 'dias', 'lote', 'ventanas', 'n_val', 'semilla') if k in P})
print('RASGOS =', list(TM.RASGOS), '| CLIP_Z =', TM.CLIP_Z)
dias_fn, cargar_fn = TM.fuente_datos('npz')
todos = list(dias_fn()); sel = TM.elegir_dias(todos, P['dias'])
print('dias disponibles:', len(todos), '| dias seleccionados:', len(sel), '| primero:', str(sel[0])[:10], '| ultimo:', str(sel[-1])[:10])
D = cargar_fn(sel)
S = TM.preparar_datos(D, T); del D
tr, va, te, emb = TM.dividir_dias(len(S['nombres']), S['t_dia'])
nom = S['nombres']
print('entrenamiento:', len(tr), nom[tr[0]], '->', nom[tr[-1]])
print('validacion   :', len(va), nom[va[0]], '->', nom[va[-1]])
print('prueba       :', len(te), nom[te[0]], '->', nom[te[-1]])
print('embargo:', emb)
cand = S['ok'] & S['lab']
print('filas candidatas: entrenamiento', int((cand & np.isin(S['dcod'], tr)).sum()), '| validacion', int((cand & np.isin(S['dcod'], va)).sum()), '| prueba', int((cand & np.isin(S['dcod'], te)).sum()))
print('segundos sin cambio (d1==0 y valido): entrenamiento %.4f | validacion %.4f | prueba %.4f' % tuple(
    float(((S['d1'] == 0) & S['v1'] & S['ok'] & np.isin(S['dcod'], x)).sum() / max(1, (S['v1'] & S['ok'] & np.isin(S['dcod'], x)).sum())) for x in (tr, va, te)))
for b in ('A', 'S', 'Sp'):
    red = BZ.hacer_red(b, T); print('parametros', b, BZ.parametros(red))
print('Sp/A = %.4f' % (BZ.parametros(BZ.hacer_red('Sp', T)) / BZ.parametros(BZ.hacer_red('A', T))))
r = json.load(open('C:/tscmp/out/prueba/RESULTADO_FINAL.json', encoding='utf-8'))
def claves(x, p='', n=0):
    if isinstance(x, dict) and n < 2:
        for k, v in x.items(): claves(v, p + '/' + k, n + 1)
    else: print('   ', p, '=', (str(x)[:90]))
claves(r)
