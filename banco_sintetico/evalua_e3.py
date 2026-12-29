"""Aplica las reglas fijadas en PROTOCOLO_E3_CONTENIDO_17-12.md (solo lectura; escribe anexo_16-12\resumen_e3.md). Ejecutar con python -B -X utf8."""
import json
import os
import sys

sys.path.insert(0, 'C:/tscmp/sintetico_15-12')
import e3_valida as V

REF = 'C:/tscmp/out/banco_memoria_sintetico'
UMBRAL = 0.90
faltan = []; res = {}
for red in ('lstm', 'gru'):
    for tarea in V.TAREAS:
        for s in V.SEMILLAS:
            r = V.leer_valido(f'{V.SALIDA}/{red}_{tarea}_s{s}.json', red, tarea, s)
            if r is None:
                faltan.append(f'{red}_{tarea}_s{s}')
            res[(red, tarea, s)] = None if r is None else r['acierto_ultima']
L = ['| red | tarea | semilla 1 | semilla 2 | semilla 3 | recuperan (≥ 0,90) |', '|---|---|---:|---:|---:|---:|']
cuenta = {}
for red in ('lstm', 'gru'):
    for tarea in V.TAREAS:
        v = [res[(red, tarea, s)] for s in V.SEMILLAS]
        cuenta[(red, tarea)] = sum(1 for x in v if x is not None and x >= UMBRAL)
        L.append(f"| {red} | {tarea} | " + ' | '.join('FALTA' if x is None else f'{x:.4f}' for x in v) + f' | {cuenta[(red, tarea)]} de 3 |')
L.append('\nReferencia (banco del 05/12, redes espigantes, mismas semillas y evaluación; no se vuelven a entrenar):\n')
L.append('| red | contenido (semillas 1-3) | último instante (semillas 1-3) |'); L.append('|---|---|---|')
for red in ('atencion', 'base', 'control'):
    fila = []
    for tarea in ('contenido', 'ultimo'):
        vs = []
        for s in V.SEMILLAS:
            try:
                vs.append(json.load(open(f'{REF}/{red}_{tarea}_s{s}.json', encoding='utf-8'))['acierto_ultima'])
            except Exception:
                vs.append(None)
        fila.append(' / '.join('—' if x is None else f'{x:.4f}' for x in vs))
    L.append(f'| {red} | {fila[0]} | {fila[1]} |')
if faltan:
    v = f'INCOMPLETO (faltan o son inválidas {len(faltan)} de 12 corridas: ' + ', '.join(faltan) + '); no se emite veredicto'
elif any(cuenta[(r, 'ultimo')] < 3 for r in ('lstm', 'gru')):
    v = 'CONTROL POSITIVO NO CUMPLIDO (el LSTM o el GRU no llega a 3 de 3 en la tarea del último instante); no se interpreta el resultado de contenido y se investiga el procedimiento'
elif any(cuenta[(r, 'contenido')] == 3 for r in ('lstm', 'gru')):
    v = 'REFUTADA (al menos una red recurrente alcanza recuperación en 3 de 3 semillas en contenido: ' + ', '.join(r for r in ('lstm', 'gru') if cuenta[(r, 'contenido')] == 3) + ')'
else:
    v = 'CONFIRMADA (ninguna red recurrente alcanza recuperación en 3 de 3 semillas en contenido y ambas cumplen el control positivo en el último instante)'
L.append(f'\n**Veredicto fijado de antemano: {v}.** Recuperaciones parciales en contenido: LSTM {cuenta[("lstm", "contenido")]} de 3, GRU {cuenta[("gru", "contenido")]} de 3.')
txt = '\n'.join(L); print(txt)
os.makedirs('C:/tscmp/sintetico_15-12/anexo_16-12', exist_ok=True)
open('C:/tscmp/sintetico_15-12/anexo_16-12/resumen_e3.md', 'w', encoding='utf-8').write(txt + '\n')
sys.exit(2 if faltan else 0)
