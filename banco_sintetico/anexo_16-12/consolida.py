"""Consolida SIN entrenar los resultados del banco sintético en una tabla maestra y una figura (paso (e) del plan de la ronda 21).
Lee: atencion/base/control en OUT, LSTM/GRU en OUT/o2 y la intervención por k en OUT/k_filas. Solo lectura; escribe en esta carpeta.
Regla de lectura (la del protocolo): recupera = acierto de la regla >= 0,90 en una semilla; reproducible = todas las semillas disponibles >= 0,90."""
import csv, glob, json, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding='utf-8')
OUT = 'C:/tscmp/out/banco_escala_15-12'
AQUI = os.path.dirname(os.path.abspath(__file__))
REDES = ['atencion', 'base', 'control', 'lstm', 'gru']
TAREAS = ['posicional', 'lejano', 'repetitivo', 'continuo2', 'mayoria5', 'tramo11', 'paridad2']
UMBRAL = 0.90


def carga():
    filas = []
    for ruta in sorted(glob.glob(f'{OUT}/*.json')) + sorted(glob.glob(f'{OUT}/o2/*.json')):
        d = json.load(open(ruta, encoding='utf-8'))
        if 'red' in d and 'acierto_regla' in d:
            filas.append(d)
    return filas


def main():
    filas = carga(); celdas = defaultdict(dict)
    for d in filas:
        celdas[(d['tarea'], round(d['p'], 2), d['red'])][d['semilla']] = d['acierto_regla']
    claves = sorted({(t, p) for (t, p, _) in celdas}, key=lambda x: (TAREAS.index(x[0]), -x[1]))
    tabla = []
    for (t, p) in claves:
        fila = {'tarea': t, 'p': p}
        for r in REDES:
            v = celdas.get((t, p, r), {})
            sem = [v[s] for s in sorted(v)]
            fila[f'{r}_n'] = len(sem)
            fila[f'{r}_aciertos'] = ' / '.join(f'{x:.3f}' for x in sem) if sem else ''
            fila[f'{r}_recuperan'] = f'{sum(x >= UMBRAL for x in sem)} de {len(sem)}' if sem else ''
        tabla.append(fila)
    campos = list(tabla[0].keys())
    with open(f'{AQUI}/tabla_maestra.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=campos); w.writeheader(); w.writerows(tabla)
    L = ['| tarea | p | atención | base | control | LSTM | GRU |', '|---|---:|---|---|---|---|---|']
    for f_ in tabla:
        L.append(f"| {f_['tarea']} | {f_['p']:.2f} | " + ' | '.join((f_[f'{r}_recuperan'] + (f" ({f_[f'{r}_aciertos']})" if f_[f'{r}_aciertos'] else '')) if f_[f'{r}_n'] else '—' for r in REDES) + ' |')
    open(f'{AQUI}/tabla_maestra.md', 'w', encoding='utf-8').write('Celdas: «k de n» semillas con acierto de la regla ≥ 0,90 (entre paréntesis, el acierto de cada semilla). — = no corrida.\n\n' + '\n'.join(L) + '\n')

    # figura: acierto medio por celda y red (puntos = semillas)
    fig, ejes = plt.subplots(1, len(REDES), figsize=(15, 6.5), sharey=True)
    etiquetas = [f'{t} p={p:.2f}' for (t, p) in claves]
    for ax, r in zip(ejes, REDES):
        for i, (t, p) in enumerate(claves):
            v = list(celdas.get((t, p, r), {}).values())
            if v:
                ax.scatter(v, [i] * len(v), s=22, color='#1f5fbf' if r == 'atencion' else '#555555', alpha=0.8, zorder=3)
        ax.axvline(UMBRAL, color='#b22222', lw=1, ls='--'); ax.axvline(0.5, color='#999999', lw=0.8, ls=':')
        ax.set_xlim(0.45, 1.02); ax.set_title(r, fontsize=11); ax.set_xlabel('acierto frente a la regla'); ax.grid(axis='x', alpha=0.25)
    ejes[0].set_yticks(range(len(claves))); ejes[0].set_yticklabels(etiquetas, fontsize=8); ejes[0].invert_yaxis()
    fig.suptitle('Banco sintético: acierto frente a la regla oculta por red (cada punto = una semilla; línea roja = 0,90)', fontsize=11)
    fig.tight_layout(); fig.savefig(f'{AQUI}/figura_recuperacion.png', dpi=160); fig.savefig(f'{AQUI}/figura_recuperacion.svg')

    # intervención por k filas
    K = []
    for ruta in sorted(glob.glob(f'{OUT}/k_filas/*.json')):
        d = json.load(open(ruta, encoding='utf-8')); k = d['k']
        K.append({'tarea': d['tarea'], 'p': d['p'], 'semilla': d['semilla'], 'normal': d['acierto_regla_normal'],
                  **{f'k{n}_{m}': k[f'{n}_{m}']['acierto_regla'] for n in (1, 10, 32) for m in ('uniforme', 'permutada')},
                  'max_dif_logits_10_vs_32': max(k['dif_logits_10_vs_32_uniforme']['max'], k['dif_logits_10_vs_32_permutada']['max'])})
    if K:
        with open(f'{AQUI}/intervencion_k.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(K[0].keys())); w.writeheader(); w.writerows(K)
    n_json = len(filas)
    print('archivos leídos:', n_json, '| celdas:', len(claves), '| filas de intervención k:', len(K))
    print(open(f'{AQUI}/tabla_maestra.md', encoding='utf-8').read())


if __name__ == '__main__':
    main()
