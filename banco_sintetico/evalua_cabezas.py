"""Aplica las reglas fijadas en PROTOCOLO_CABEZAS_16-12.md a las salidas de cabezas\ (solo lectura; escribe resumen_cabezas.md en anexo_16-12).
Referencia de la red de la tesis (DM 32, 4 cabezas): curva_n\ (posicional 0,60) y archivos atencion_* del banco (mayoria5, tramo11 p 0,80), mismas semillas."""
import json
import os

SAL = 'C:/tscmp/out/banco_escala_15-12'
SEM = (20269001, 20269002, 20269003)
UMBRAL = 0.90


def leer(f):
    return json.load(open(f, encoding='utf-8')) if os.path.exists(f) else None


def punto(r, pasos):
    for q in r['puntos']:
        if q['pasos'] == pasos:
            return q
    return None


def n_estrella(r):
    pts = r['puntos']; res = None
    for i in range(len(pts)):
        if all(q['acierto_regla'] >= UMBRAL for q in pts[i:]):
            res = pts[i]['N']; break
    return res


def cuenta(rs, pasos):
    return sum(1 for r in rs if r and punto(r, pasos) and punto(r, pasos)['acierto_regla'] >= UMBRAL)


L = []; cnt = {}
for tarea, p, pasos in (('posicional', 0.60, 4000), ('mayoria5', 0.80, 4000), ('tramo11', 0.80, 4000)):
    L.append(f'\n### {tarea} p={p:.2f}, N=128 000 (paso {pasos}): acierto de la regla por semilla\n')
    L.append('| configuración | parámetros | semilla 1 | semilla 2 | semilla 3 | recuperan (≥0,90) | N* por semilla |'); L.append('|---|---:|---:|---:|---:|---:|---|')
    filas = {}
    for c in ('d32h4 (tesis, referencia)', 'd40h4', 'd40h10'):
        rs = []
        for s in SEM:
            if c.startswith('d32h4'):
                f = f'{SAL}/curva_n/atencion_posicional_p0.60_s{s}.json' if tarea == 'posicional' else f'{SAL}/atencion_{tarea}_p{p:.2f}_s{s}.json'
                r = leer(f)
                if r and tarea != 'posicional':          # el banco guarda un solo punto final (4 000 pasos)
                    r = {'parametros': r['parametros'], 'puntos': [{'pasos': 4000, 'N': 128000, 'acierto_regla': r['acierto_regla']}]}
            else:
                r = leer(f'{SAL}/cabezas/{c}_{tarea}_p{p:.2f}_s{s}.json')
            rs.append(r)
        filas[c] = rs
        ac = [f"{punto(r, pasos)['acierto_regla']:.3f}" if r and punto(r, pasos) else 'FALTA' for r in rs]
        nes = [str(n_estrella(r)) if r and tarea == 'posicional' else '—' for r in rs]
        npar = next((r['parametros'] for r in rs if r), '?')
        L.append(f"| {c} | {npar} | {ac[0]} | {ac[1]} | {ac[2]} | {cuenta(rs, pasos)}/3 | {', '.join(nes)} |")
    cnt[tarea] = (cuenta(filas['d40h10'], pasos), cuenta(filas['d40h4'], pasos))
faltan = [f'{c}_{t}_p{p:.2f}_s{s}' for c in ('d40h4', 'd40h10') for t, p, pasos in (('posicional', 0.60, 4000), ('mayoria5', 0.80, 4000), ('tramo11', 0.80, 4000)) for s in SEM
          if not (leer(f'{SAL}/cabezas/{c}_{t}_p{p:.2f}_s{s}.json') and punto(leer(f'{SAL}/cabezas/{c}_{t}_p{p:.2f}_s{s}.json'), pasos))]
dP, dM, dT = (cnt[t][0] - cnt[t][1] for t in ('posicional', 'mayoria5', 'tramo11'))
if faltan:
    v = f'INCOMPLETO (faltan {len(faltan)} de 18 corridas o puntos: {", ".join(faltan)}); no hay veredicto'
elif dP > 0 and dM >= 0 and dT >= 0:
    v = 'SUPERIOR (descriptivo; requiere confirmación con semillas nuevas)'
elif dP < 0 and dM <= 0 and dT <= 0:
    v = 'INFERIOR'
elif dP == 0 and dM == 0 and dT == 0:
    v = 'EQUIVALENTE'
else:
    v = 'MIXTO (sin conclusión)'
L.append(f'\nDiferencias de semillas que recuperan (10 cabezas − 4 cabezas, DM 40): posicional 0,60 = {dP:+d}; mayoria5 = {dM:+d}; tramo11 = {dT:+d}.')
L.append(f'**Veredicto fijado de antemano: 10 cabezas frente a 4 cabezas (mismo DM 40): {v}.** Predicción fijada: EQUIVALENTE (acertada solo si el veredicto es EQUIVALENTE; MIXTO no la confirma).')
L.append('\nIntervención de pesos (acierto de la regla, normal / uniforme / permutada) por corrida:')
for c in ('d40h4', 'd40h10'):
    for tarea, p in (('posicional', 0.60), ('mayoria5', 0.80), ('tramo11', 0.80)):
        for s in SEM:
            r = leer(f'{SAL}/cabezas/{c}_{tarea}_p{p:.2f}_s{s}.json')
            if r:
                L.append(f"- {c} {tarea} s{s % 10}: {r['puntos'][-1]['acierto_regla']:.3f} / {r['uniforme']['acierto_regla']:.3f} / {r['permutada']['acierto_regla']:.3f}")
txt = '\n'.join(L); print(txt)
os.makedirs('C:/tscmp/sintetico_15-12/anexo_16-12', exist_ok=True)
open('C:/tscmp/sintetico_15-12/anexo_16-12/resumen_cabezas.md', 'w', encoding='utf-8').write(txt + '\n')
