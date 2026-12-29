"""Aplica las reglas fijadas en PROTOCOLO_E2_SEMILLAS_16-12.md (solo lectura; escribe anexo_16-12\resumen_e2.md). Ejecutar con python -B -X utf8."""
import os
import sys

sys.path.insert(0, 'C:/tscmp/sintetico_15-12')
import e2_valida as V

SAL = 'C:/tscmp/out/banco_escala_15-12'
SEM = (20269001, 20269002, 20269003)
UMBRAL = 0.90
# (tarea, p, semillas nuevas, ¿hay señal?)
CELDAS_ATENCION = (('posicional', 1.00, SEM, True), ('posicional', 0.50, SEM[1:], False), ('lejano', 1.00, SEM[1:], True), ('repetitivo', 1.00, SEM[1:], True), ('repetitivo', 0.50, SEM[1:], False),
                   ('continuo2', 1.00, SEM[1:], True), ('mayoria5', 1.00, SEM[1:], True), ('tramo11', 1.00, SEM[1:], True))
CONTROLES_CURVA = ((0.60, SEM[1:]), (0.55, SEM[1:]), (0.52, SEM[1:]))

L = []; faltan = []; refuta = []; investigar = []
L.append('### Red con atención: acierto frente a la regla por semilla (4 000 pasos)\n')
L.append('| tarea y p | señal | semilla 1 | semilla 2 | semilla 3 | recuperan |'); L.append('|---|---|---:|---:|---:|---:|')
for tarea, p, nuevas, senal in CELDAS_ATENCION:
    vals = []
    for s in SEM:
        clave = f'atencion_{tarea}_p{p:.2f}_s{s}'; r = V.leer(f'{SAL}/{clave}.json')
        if s == SEM[0] and not (tarea == 'posicional' and p == 1.00):
            vals.append(r['acierto_regla'] if r and V.valida_atencion(r, tarea, p, s) else None)      # semilla 1 ya existente
            if vals[-1] is None:
                faltan.append(clave)
            continue
        if r is not None and V.valida_atencion(r, tarea, p, s):
            vals.append(r['acierto_regla'])
        else:
            vals.append(None); faltan.append(clave)
    k = sum(1 for v in vals if v is not None and v >= UMBRAL)
    L.append(f"| {tarea}, p = {p:.2f} | {'sí' if senal else 'no (placebo)'} | " + ' | '.join('FALTA' if v is None else f'{v:.3f}' for v in vals) + f' | {k} de 3 |')
    if None not in vals:
        if senal and k < 3:
            refuta.append(f'{tarea} p={p:.2f} ({k} de 3)')
        if not senal and k > 0:
            investigar.append(f'{tarea} p={p:.2f} placebo con {k} semilla(s) ≥ 0,90')
L.append('\n### Curva de tamaño de muestra: red de control, acierto máximo en los cinco puntos por semilla\n')
L.append('| p | semilla 1 | semilla 2 | semilla 3 | puntos ≥ 0,90 |'); L.append('|---:|---:|---:|---:|---:|')
for p, nuevas in CONTROLES_CURVA:
    mx = []; n090 = 0
    for s in SEM:
        clave = f'control_posicional_p{p:.2f}_s{s}'; r = V.leer(f'{SAL}/curva_n/{clave}.json')
        if r is not None and V.valida_curva(r, 'control', p, s):
            aciertos = [q['acierto_regla'] for q in r['puntos']]; mx.append(max(aciertos)); n090 += sum(1 for a in aciertos if a >= UMBRAL)
        else:
            mx.append(None); faltan.append(clave)
    L.append(f'| {p:.2f} | ' + ' | '.join('FALTA' if v is None else f'{v:.3f}' for v in mx) + f' | {n090} |')
    if None not in mx and n090 > 0:
        investigar.append(f'control p={p:.2f} con {n090} punto(s) ≥ 0,90')
if faltan:
    v = f'INCOMPLETO (faltan o son inválidas {len(faltan)} de las 33 corridas utilizadas, 23 nuevas y 10 existentes: ' + ', '.join(faltan) + '); no se emite veredicto'
elif investigar or refuta:
    v = 'REFUTADA' + (' en el control o el placebo (se investiga antes de interpretar): ' + '; '.join(investigar) if investigar else '') + (('; ' if investigar else '') + 'REFUTADA en celdas con señal: ' + '; '.join(refuta) if refuta else '')
else:
    v = 'CONFIRMADA (las 8 celdas de la red con atención se comportan como se predijo y los controles quedan por debajo de 0,90)'
L.append(f'\n**Veredicto fijado de antemano: {v}.**')
txt = '\n'.join(L); print(txt)
os.makedirs('C:/tscmp/sintetico_15-12/anexo_16-12', exist_ok=True)
open('C:/tscmp/sintetico_15-12/anexo_16-12/resumen_e2.md', 'w', encoding='utf-8').write(txt + '\n')
sys.exit(2 if faltan else 0)        # una refutación válida no es un fallo técnico
