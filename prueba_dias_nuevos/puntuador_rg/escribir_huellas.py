"""Huellas de todo lo que usa la prueba de RG → C:/tscmp/ext_cohorte_rg/HUELLAS_RG.txt. No puntúa nada ni lee datos nuevos.

  escribir_huellas.py faltan                       dice qué falta. No escribe nada.
  escribir_huellas.py escribir                     las escribe, solo si están completas todas las redes.
  escribir_huellas.py escribir --sin "Sp 20265022,A 20261022"
                                                   si llega la hora límite con redes sin terminar: hay que nombrarlas exactamente. Su contraste quedará sin decisión.
Se niega desde el primer día de la prueba (00:00 UTC) y si el archivo ya existe."""
import redes_congeladas as R
import argparse, datetime as dt, glob, os, platform, sys
import entradas_rg as E, reglas_rg as G

AQUI, COHORTE = 'C:/tscmp/puntuador_rg', 'C:/tscmp/ext_cohorte_rg'; HUELLAS = COHORTE + '/HUELLAS_RG.txt'
DOCUMENTOS = [f'{COHORTE}/{f}' for f in ('PROTOCOLO_COHORTE_RG_23-12.md', 'ACLARACION_23-12.md', 'DECISION_AUTOR_23-12.md')]
GRABADOR = [f'{E.FUENTE_GRABADOR}/{f}' for f in ('grabador_100ms.py', 'leer_100ms.py', 'tia1s_rasgos_vivo.py')] + [os.path.dirname(E.FUENTE_GRABADOR) + '/LLEVAR_A_OTRA_PC/grabador_100ms.exe']
ENTRENAMIENTO = [f'C:/tscmp/{f}' for f in ('ext_micro/construir_micro.py', 'ext_micro/preparar_final.py', 'ext_micro/entrenar_micro.py', 'ext_rg_tesis/entrenar_rg.py', 'ext_rg_tesis/entrenar_rg2.py',
                                         'ext_rg_tesis/tabulares_rg.py', 'ext_rg_tesis/tesis100.py', 'ext_rg_tesis/02_protocolo_tesis100.md', 'src/todos_los_dias.py')]
SOLO_REGISTRO = '# --- solo registro: cómo se grabó y se entrenó. Si cambian se avisa, pero no se usan al abrir'
ahora = lambda: dt.datetime.now(dt.timezone.utc)


def entorno():
    import joblib, numba, numpy, sklearn, torch
    return ' | '.join(f'{n} {v}' for n, v in (('python', platform.python_version()), ('numpy', numpy.__version__), ('torch', torch.__version__), ('scikit-learn', sklearn.__version__), ('numba', numba.__version__), ('joblib', joblib.__version__)))


def modulos_usados():
    """Archivos de código propios que están cargados de verdad en este proceso."""
    F = {os.path.abspath(f).replace('\\', '/') for m in list(sys.modules.values()) if (f := getattr(m, '__file__', None))}
    return sorted(f for f in F if f.startswith(('C:/tscmp/', E.FUENTE_GRABADOR)) and not f.startswith(AQUI + '/'))


def que_falta():
    return {(n, s): p for n, s in R.CORRIDAS if (p := R.problema(n, s))}


def comunes():
    """Lo que, si cambia, impide abrir: protocolo, este programa, código que interviene y escalados."""
    for n, r in R.CATALOGO.items():
        if r.tipo in ('rg', 'tesis'): R.construir_red(n)
    return DOCUMENTOS + sorted(f.replace('\\', '/') for f in glob.glob(AQUI + '/*.py')) + modulos_usados() + E.ARCHIVOS_ESCALADO


def escribir(sin=(), destino=HUELLAS):
    if ahora() >= dt.datetime.fromisoformat(G.PRIMER_DIA).replace(tzinfo=dt.timezone.utc): raise SystemExit('se niega: la prueba ya empezó y las huellas tenían que estar antes')
    if os.path.exists(destino): raise SystemExit(f'se niega: ya existe {destino}')
    falta = que_falta(); nombres = {R.nombre(*k) for k in falta}
    if nombres != set(sin): raise SystemExit(f'se niega: faltan {sorted(nombres) or "0 redes"} y se han declarado {sorted(sin) or "0 redes"}')
    linea = lambda f: f'{R.sha(f)}  {f}\n'
    T = f'# Huellas de la prueba de RG. {ahora():%d/%m/%Y %H:%M:%S} UTC\n# entorno: {entorno()}\n' + ''.join(f'# FALTA {n}: {falta[k]}\n' for k in falta for n in [R.nombre(*k)])
    T += '# --- documentos, código y escalados\n' + ''.join(map(linea, comunes())) + '# --- pesos y registros\n' + ''.join(linea(f) for k in R.CORRIDAS if k not in falta for f in R.archivos(*k))
    T += SOLO_REGISTRO + '\n' + ''.join(map(linea, GRABADOR + ENTRENAMIENTO))
    with open(destino + '.tmp', 'w', encoding='utf-8', newline='\n') as f: f.write(T)
    os.rename(destino + '.tmp', destino); return R.sha(destino)


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('orden', choices=('faltan', 'escribir')); a.add_argument('--sin', default=''); a = a.parse_args()
    if a.orden == 'escribir': print('escrito', HUELLAS, 'SHA-256', escribir([x.strip() for x in a.sin.split(',') if x.strip()]))
    else:
        F = que_falta(); print(f'{len(R.CORRIDAS) - len(F)} de {len(R.CORRIDAS)} corridas completas'); [print('  falta', R.nombre(*k), '·', p) for k, p in F.items()]
        print('se puede escribir' if not F else 'todavía no se puede escribir')
