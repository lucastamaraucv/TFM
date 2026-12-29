"""Aplica las reglas fijadas en PROTOCOLO_CURVA_N_16-12.md a las salidas de curva_n\ (solo lectura; escribe resumen_curva_n.md y .csv en anexo_16-12).
Recupera en un punto = acierto frente a la regla >= 0,90. N* = menor punto desde el cual TODOS los siguientes recuperan. Por semilla, sin promediar."""
import csv, glob, json, os, sys
sys.stdout.reconfigure(encoding='utf-8')
D = 'C:/tscmp/out/banco_escala_15-12/curva_n'
AQUI = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'anexo_16-12')
UMBRAL = 0.90
PUNTOS = (625, 3125, 4000, 9375, 12500)


def nstar(pts):
    ac = {q['pasos']: q['acierto_regla'] for q in pts}
    for i, s in enumerate(PUNTOS):
        sig = [ac[x] for x in PUNTOS[i:] if x in ac]
        if sig and len(sig) == len(PUNTOS) - i and all(a >= UMBRAL for a in sig):
            return s * 32
    return None


def main():
    corridas = []
    for f in sorted(glob.glob(f'{D}/*.json')):
        d = json.load(open(f, encoding='utf-8')); corridas.append(d)
    corridas.sort(key=lambda d: (d['red'], -d['p'], d['semilla']))
    L = ['| red | p | semilla | ' + ' | '.join(f'N={s * 32:,}'.replace(',', ' ') for s in PUNTOS) + ' | N* |', '|---|---:|---:|' + '---:|' * (len(PUNTOS) + 1)]
    filas = []
    for d in corridas:
        ac = {q['pasos']: q['acierto_regla'] for q in d['puntos']}
        ns = nstar(d['puntos']); filas.append({'red': d['red'], 'p': d['p'], 'semilla': d['semilla'], **{f'N{s * 32}': ac.get(s) for s in PUNTOS}, 'N_estrella': ns})
        L.append(f"| {d['red']} | {d['p']:.2f} | {d['semilla'] % 10} | " + ' | '.join(f'{ac[s]:.3f}' if s in ac else '—' for s in PUNTOS) + f" | {ns if ns else 'no'} |")
    # predicciones fijadas antes
    P = []
    anc = [d for d in corridas if d['red'] == 'atencion' and abs(d['p'] - 0.65) < 1e-9 and d['semilla'] == 20269001]
    if anc:
        a4 = [q for q in anc[0]['puntos'] if q['pasos'] == 4000]
        if a4:
            P.append(f"(1) Ancla p=0,65, 4 000 pasos: acierto {a4[0]['acierto_regla']:.3f} frente a 1,000 del banco → {'CUMPLE' if abs(a4[0]['acierto_regla'] - 1.0) <= 0.01 else 'NO CUMPLE: investigar implementación'}")
    fuera = [(d['red'], d['p'], q['pasos'], round(q['acierto_regla'], 3)) for d in corridas if d['red'] == 'control' or abs(d['p'] - 0.5) < 1e-9 for q in d['puntos'] if not 0.45 <= q['acierto_regla'] <= 0.55]
    ctr = [d for d in corridas if d['red'] == 'control' or abs(d['p'] - 0.5) < 1e-9]
    P.append(f"(2) Placebo y controles ({len(ctr)} corridas listas) entre 0,45 y 0,55 en todos los puntos → {'CUMPLE' if not fuera else 'NO CUMPLE: ' + str(fuera)}")
    texto = f'Corridas leídas: {len(corridas)} de 14.\n\n' + '\n'.join(L) + '\n\n' + '\n'.join(P) + '\n(3) Oráculo AUC = p ± 0,01: comprobado antes de entrenar (0,6496; 0,6000; 0,5500; 0,5194; 0,4998).\n'
    open(f'{AQUI}/resumen_curva_n.md', 'w', encoding='utf-8').write(texto)
    if filas:
        with open(f'{AQUI}/resumen_curva_n.csv', 'w', newline='', encoding='utf-8') as g:
            w = csv.DictWriter(g, fieldnames=list(filas[0].keys())); w.writeheader(); w.writerows(filas)
    print(texto)


if __name__ == '__main__':
    main()
