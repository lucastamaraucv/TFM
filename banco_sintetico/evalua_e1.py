"""Aplica las reglas fijadas en PROTOCOLO_E1_16-12.md a las salidas de e1\ (solo lectura; escribe anexo_16-12\resumen_e1.md). Ejecutar con python -B -X utf8."""
import json
import os
import sys

sys.path.insert(0, 'C:/tscmp/sintetico_15-12')
import e1_valida as V

SAL = 'C:/tscmp/out/banco_escala_15-12'
SEM = (20269001, 20269002, 20269003)
TAREAS = (('posicional', 0.80), ('posicional', 0.65), ('lejano', 0.80), ('repetitivo', 0.80), ('continuo2', 0.80), ('mayoria5', 0.80))
UMBRAL = 0.90


def leer(f):
    try:
        return json.load(open(f, encoding='utf-8'))
    except Exception:
        return None


def pt(r, pasos):
    return next((q for q in (r or {}).get('puntos', []) if q['pasos'] == pasos), None)


L = []; faltan = []; sin_ref = []; celdas = {}; identidad = []
for red in ('lstm', 'gru'):
    for tarea, p in TAREAS:
        a4, a12 = [], []
        for s in SEM:
            clave = f'{red}_{tarea}_p{p:.2f}_s{s}'
            r = V.leer_valido(f'{SAL}/e1/{clave}.json', red, tarea, p, s); o = leer(f'{SAL}/o2/{clave}.json')
            if r is None:
                faltan.append(clave); a4.append(None); a12.append(None); continue
            a4.append(pt(r, 4000)['acierto_regla']); a12.append(pt(r, 12500)['acierto_regla'])
            if isinstance(o, dict) and isinstance(o.get('acierto_regla'), (int, float)):
                identidad.append((clave, abs(pt(r, 4000)['acierto_regla'] - o['acierto_regla'])))
            else:
                sin_ref.append(clave)
        celdas[(red, tarea, p)] = (a4, a12)
L.append('| red | tarea y p | acierto a 4 000 pasos (3 semillas) | recuperan a 4 000 | acierto a 12 500 pasos (3 semillas) | recuperan a 12 500 |'); L.append('|---|---|---|---:|---|---:|')
fmt = lambda v: ' / '.join('FALTA' if x is None else f'{x:.3f}' for x in v)
cuenta = lambda v: sum(1 for x in v if x is not None and x >= UMBRAL)
for (red, tarea, p), (a4, a12) in celdas.items():
    L.append(f'| {red} | {tarea}, p = {p:.2f} | {fmt(a4)} | {cuenta(a4)} de 3 | {fmt(a12)} | {cuenta(a12)} de 3 |')
completas = [c for c, (a4, a12) in celdas.items() if None not in a12]
tres = [c for c in completas if cuenta(celdas[c][1]) == 3]
parcial = [c for c in completas if 1 <= cuenta(celdas[c][1]) < 3]
mx = max((x[1] for x in identidad), default=None)
if faltan:
    v = f'INCOMPLETO (faltan o son inválidas {len(faltan)} de 36 corridas); no se emite veredicto por falta de resultados válidos'
elif sin_ref or len(identidad) != 36 or mx >= 1e-9:
    v = f'INCOMPLETO (control de identidad no cumplido: referencias o2 válidas {len(identidad)} de 36, diferencia máxima {mx}); no se emite veredicto y se investiga'
elif tres:
    v = 'REFUTADA (al ampliar el entrenamiento a 12 500 pasos, al menos una celda recurrente alcanzó recuperación en 3 de 3 semillas: ' + '; '.join(f'{c[0]} {c[1]} p={c[2]:.2f}' for c in tres) + ')'
else:
    v = 'CONFIRMADA (ninguna celda recurrente alcanzó recuperación en 3 de 3 semillas a 12 500 pasos)'
L.append(f'\nPredicción fijada: ninguna celda (LSTM o GRU × 6 condiciones) llega a 3 de 3 a 12 500 pasos. **Veredicto: {v}.**')
L.append(f'Celdas con recuperación parcial (1 o 2 de 3) a 12 500 pasos: {len(parcial)} de 12' + (': ' + '; '.join(f'{c[0]} {c[1]} p={c[2]:.2f} ({cuenta(celdas[c][1])} de 3)' for c in parcial) if parcial else '.'))
if identidad:
    L.append(f'\nControl de identidad a 4 000 pasos frente a o2\ ({len(identidad)} corridas): diferencia máxima de acierto = {mx:.2e} ' + ('(idénticas)' if mx < 1e-9 else '(NO idénticas: se declara; el veredicto usa solo los 12 500 pasos)'))
txt = '\n'.join(L); print(txt)
os.makedirs('C:/tscmp/sintetico_15-12/anexo_16-12', exist_ok=True)
open('C:/tscmp/sintetico_15-12/anexo_16-12/resumen_e1.md', 'w', encoding='utf-8').write(txt + '\n')
