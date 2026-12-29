"""Aplica las reglas fijadas en PROTOCOLO_BARRIDO_CABEZAS_16-12.md (solo lectura; escribe anexo_16-12\resumen_barrido.md). Ejecutar con python -B -X utf8."""
import itertools
import math
from decimal import Decimal
import os
import statistics as st
import sys

sys.path.insert(0, 'C:/tscmp/sintetico_15-12')
import barrido_valida as V

SAL = 'C:/tscmp/out/banco_escala_15-12/barrido'
CONFIGS = ('d32h1', 'd32h2', 'd32h4', 'd32h8', 'd32h16')
NOMBRE = {'d32h1': '1 cabeza', 'd32h2': '2 cabezas', 'd32h4': '4 cabezas (tesis)', 'd32h8': '8 cabezas', 'd32h16': '16 cabezas'}
TAREAS = (('posicional', 0.60), ('continuo2', 0.80), ('tramo11', 0.80))
SEM = (20269101, 20269102, 20269103, 20269104, 20269105)
UMBRAL, T95 = 0.90, 2.776                                  # t de Student, 4 grados de libertad
DELTA = Decimal('0.01')                                     # las decisiones se toman con aritmética decimal exacta sobre los aciertos registrados

datos = {}; faltan = []
for c in CONFIGS:
    for t, p in TAREAS:
        for s in SEM:
            clave = f'{c}_{t}_p{p:.2f}_s{s}'
            r = V.leer_valido(f'{SAL}/{clave}.json', c, t, p, s)
            if r is None:
                faltan.append(clave)
            else:
                datos[(c, t, s)] = r
L = []
if faltan:
    L.append(f'**Veredicto fijado de antemano: INCOMPLETO (faltan o son inválidas {len(faltan)} de 75 corridas: ' + ', '.join(faltan[:20]) + (' …' if len(faltan) > 20 else '') + '); no se emite veredicto.**')
    txt = '\n'.join(L); print(txt); os.makedirs('C:/tscmp/sintetico_15-12/anexo_16-12', exist_ok=True)
    open('C:/tscmp/sintetico_15-12/anexo_16-12/resumen_barrido.md', 'w', encoding='utf-8').write(txt + '\n'); sys.exit(2)


def puntaje(c, s):
    """Acierto de la regla promediado en los cinco puntos de control y luego entre las tres tareas (mismo peso por tarea), en aritmética decimal exacta."""
    por_tarea = [sum(Decimal(repr(q['acierto_regla'])) for q in datos[(c, t, s)]['puntos']) / 5 for t, _ in TAREAS]
    return sum(por_tarea) / 3


S = {c: [puntaje(c, s) for s in SEM] for c in CONFIGS}
media = {c: sum(S[c]) / 5 for c in CONFIGS}
L.append('### Métrica primaria: acierto de la regla promedio (cinco puntos de control, tres tareas), por semilla\n')
L.append('| configuración | parámetros | ' + ' | '.join(f'semilla {i + 1}' for i in range(5)) + ' | promedio |'); L.append('|---|---:|' + '---:|' * 6)
for c in CONFIGS:
    L.append(f'| {NOMBRE[c]} | {V.PARAMETROS[c]} | ' + ' | '.join(f'{float(x):.4f}' for x in S[c]) + f' | **{float(media[c]):.4f}** |')
maximo = max(media.values())
mejores = [c for c in CONFIGS if media[c] == maximo]          # si varias comparten exactamente el máximo se informan todas, sin desempate
mejor = mejores[0]
L.append('\n### Contrastes pareados por semilla (A − B; IC del 95 % con t de Student, solo como referencia frágil con 5 semillas)\n')
L.append('| A | B | diferencia media | semillas con A > B | IC 95 % |'); L.append('|---|---|---:|---:|---|')
dif = {}
for a, b in itertools.permutations(CONFIGS, 2):
    d = [x - y for x, y in zip(S[a], S[b])]; m = sum(d) / 5; df = [float(x) for x in d]; mf = st.mean(df); h = T95 * st.stdev(df) / math.sqrt(5); dif[(a, b)] = (m, sum(1 for x in d if x > 0), (mf - h, mf + h))
    if CONFIGS.index(a) < CONFIGS.index(b):
        L.append(f'| {NOMBRE[a]} | {NOMBRE[b]} | {float(m):+.4f} | {dif[(a, b)][1]} de 5 | [{mf - h:+.4f}; {mf + h:+.4f}] |')
consistente = len(mejores) == 1 and all(dif[(mejor, r)][0] >= DELTA and dif[(mejor, r)][1] >= 4 for r in CONFIGS if r != mejor)
empates = [f'{NOMBRE[a]} y {NOMBRE[b]}' for a, b in itertools.combinations(CONFIGS, 2) if abs(dif[(a, b)][0]) < DELTA]
L.append('\n### Resultados secundarios por configuración y tarea\n')
L.append('| configuración | tarea y p | semillas que recuperan a 128 000 ejemplos | semillas que recuperan a 400 000 ejemplos | acierto medio a 400 000 | N* por semilla | pared media (min) |'); L.append('|---|---|---:|---:|---:|---|---:|')
for c in CONFIGS:
    for t, p in TAREAS:
        rs = [datos[(c, t, s)] for s in SEM]; pt = lambda r, pasos: next(q for q in r['puntos'] if q['pasos'] == pasos)
        def nstar(r):
            pts = r['puntos']
            for i in range(len(pts)):
                if all(q['acierto_regla'] >= UMBRAL for q in pts[i:]):
                    return str(pts[i]['N'])
            return '>400000'
        L.append(f"| {NOMBRE[c]} | {t}, p = {p:.2f} | {sum(1 for r in rs if pt(r, 4000)['acierto_regla'] >= UMBRAL)} de 5 | {sum(1 for r in rs if pt(r, 12500)['acierto_regla'] >= UMBRAL)} de 5 | {st.mean(pt(r, 12500)['acierto_regla'] for r in rs):.3f} | {', '.join(nstar(r) for r in rs)} | {st.mean(r['pared_s'] for r in rs) / 60:.0f} |")
h4_dentro = maximo - media['d32h4'] < DELTA
L.append(f"\nMejor(es) promedio(s) observado(s): **{' y '.join(NOMBRE[c] for c in mejores)}** ({float(maximo):.4f}); 4 cabezas: {float(media['d32h4']):.4f} (diferencia con el mejor: {float(maximo - media['d32h4']):.4f}).")
L.append('Superioridad descriptiva consistente del mejor (ventaja ≥ 0,01 frente a cada otra y en al menos 4 de 5 semillas): ' + ('SÍ' if consistente else 'NO (no concluyente)') + '.')
L.append('Pares con empate práctico (|diferencia| < 0,01): ' + ('; '.join(empates) if empates else 'ninguno') + '.')
L.append(f"**Veredicto fijado de antemano sobre la predicción (4 cabezas queda a menos de 0,01 del mejor promedio; se evalúa independientemente de la superioridad consistente): {'CUMPLIDA' if h4_dentro else 'REFUTADA'}.**")
txt = '\n'.join(L); print(txt)
os.makedirs('C:/tscmp/sintetico_15-12/anexo_16-12', exist_ok=True)
open('C:/tscmp/sintetico_15-12/anexo_16-12/resumen_barrido.md', 'w', encoding='utf-8').write(txt + '\n')
