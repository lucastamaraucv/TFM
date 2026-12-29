"""Cronograma época a época de la cadena de la red híbrida A con ventana de 5 h (solo lectura de logs; no toca el entrenamiento).

Uso: python cronograma_hibrido5h.py [variante=con] [ultima_epoca=46]
- Épocas hechas: hora real de fin, duración, AUC de parada (solo seguimiento) y BCE.
- Épocas pendientes: hora estimada con la media de las últimas 5 duraciones medidas.
- Marca la parada más temprana posible con la regla sellada: max(24, mejor época + 10).
"""
import datetime as dt
import json
import os
import re
import sys

RAIZ = 'C:/tscmp/out/hibrido5h'
MINIMO_EPOCAS, PACIENCIA, TOPE = 24, 10, 80
EPOCAS_HABITUAL_A, EPOCAS_MAX_A = 35, 46          # historial de A (5 semillas, panel, walk-forward, multiescala)
PATRON = re.compile(r'^(\d\d:\d\d:\d\d) \[A/(\w+) K=60\] ep +(\d+) loss_tr ([\d.]+) bce_parada ([\d.]+) '
                    r'auc_parada ([\d.]+).*?\| mejor (\d+) \| sin mejora (\d+) \| (\d+)s')


def fecha_lanzamiento():
    texto = open(os.path.join(RAIZ, 'SELLO_SHA256_Y_LANZAMIENTO.txt'), encoding='utf-8-sig').read()
    return dt.datetime.strptime(re.search(r'lanzado (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)', texto).group(1), '%Y-%m-%d %H:%M:%S')


def leer_epocas(variante, inicio):
    ruta = os.path.join(RAIZ, f'A_{variante}_K60.log')
    if not os.path.exists(ruta):
        return []
    epocas, previo = [], inicio
    for linea in open(ruta, encoding='utf-8', errors='replace'):
        m = PATRON.match(linea)
        if not m:
            continue
        hora = dt.datetime.combine(previo.date(), dt.time.fromisoformat(m.group(1)))
        if hora < previo:                                   # pasó la medianoche
            hora += dt.timedelta(days=1)
        previo = hora
        epocas.append({'ep': int(m.group(3)), 'fin': hora, 'bce': float(m.group(5)), 'auc': float(m.group(6)),
                       'mejor': int(m.group(7)), 'sin_mejora': int(m.group(8)), 'seg': int(m.group(9))})
    return epocas


def hhmm(t):
    return t.strftime('%d/%m %H:%M')


def main():
    variante = sys.argv[1] if len(sys.argv) > 1 else 'con'
    ultima = int(sys.argv[2]) if len(sys.argv) > 2 else EPOCAS_MAX_A
    referencia = json.load(open(os.path.join(RAIZ, 'REFERENCIA_PARADA.json'), encoding='utf-8'))['pesos']['A']['auc_en_filas_de_parada']
    inicio = fecha_lanzamiento()
    epocas = leer_epocas(variante, inicio)
    ahora = dt.datetime.now()
    if not epocas:
        print(f'A/{variante}: todavía sin épocas terminadas ({ahora:%H:%M}).')
        return
    duraciones = [e['seg'] for e in epocas[-5:]]
    media = sum(duraciones) / len(duraciones)
    ultima_hecha = epocas[-1]
    mejor = ultima_hecha['mejor']
    parada_temprana = max(MINIMO_EPOCAS, mejor + PACIENCIA)
    mejor_auc = max(e['auc'] for e in epocas)

    print(f'## Cronograma A/{variante} con 5 h (actualizado {ahora:%d/%m %H:%M})')
    print(f'- Épocas hechas: {len(epocas)} | duración media (últimas {len(duraciones)}): {media:.0f} s ({media/60:.1f} min)')
    print(f'- Mejor época por BCE: {mejor} | AUC más alto visto: {mejor_auc:.4f} | línea A 32 s: {referencia:.4f} '
          f'(diferencia {mejor_auc - referencia:+.4f})')
    print(f'- Si no vuelve a mejorar, la parada más temprana posible es la época {parada_temprana}\n')
    print('| Época | Estado | Fin | Duración | AUC parada | vs línea 0,9040 | Nota |')
    print('|---|---|---|---|---|---|---|')
    for e in epocas:
        nota = '★ mejor por BCE' if e['ep'] == mejor else ''
        print(f"| {e['ep']} | ✅ hecha | {hhmm(e['fin'])} | {e['seg']/60:.1f} min | {e['auc']:.4f} | {e['auc'] - referencia:+.4f} | {nota} |")
    for ep in range(ultima_hecha['ep'] + 1, max(ultima, parada_temprana) + 1):
        fin = ultima_hecha['fin'] + dt.timedelta(seconds=media * (ep - ultima_hecha['ep']))
        notas = []
        if ep == parada_temprana:
            notas.append('parada más temprana posible')
        if ep == MINIMO_EPOCAS:
            notas.append('mínimo para poder parar')
        if ep == EPOCAS_HABITUAL_A:
            notas.append('habitual en A')
        if ep == EPOCAS_MAX_A:
            notas.append('la más lenta que tuvo A')
        print(f"| {ep} | ⏳ estimada | {hhmm(fin)} | — | — | — | {'; '.join(notas)} |")

    fin_minimo = ultima_hecha['fin'] + dt.timedelta(seconds=media * (parada_temprana - ultima_hecha['ep']))
    fin_habitual = ultima_hecha['fin'] + dt.timedelta(seconds=media * max(0, EPOCAS_HABITUAL_A - ultima_hecha['ep']))
    fin_lento = ultima_hecha['fin'] + dt.timedelta(seconds=media * max(0, EPOCAS_MAX_A - ultima_hecha['ep']))
    print('\n## Resto de la cadena (estimado con la misma duración por época)')
    print('| Escenario | Fin de A/con | Fin de A/sin (veredicto) | Fin de A/rezag |')
    print('|---|---|---|---|')
    for nombre, fin_con, n in (('Rápido', fin_minimo, parada_temprana), ('Habitual', fin_habitual, EPOCAS_HABITUAL_A),
                               ('Lento', fin_lento, EPOCAS_MAX_A)):
        if variante != 'con':
            break
        bloque = dt.timedelta(seconds=media * n)
        print(f'| {nombre} ({n} épocas) | {hhmm(fin_con)} | {hhmm(fin_con + bloque)} | {hhmm(fin_con + 2 * bloque)} |')


if __name__ == '__main__':
    main()
