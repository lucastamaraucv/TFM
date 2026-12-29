"""R43: sellado SHA-256. `python sellar_r43.py sellar` escribe SHA256SUMS_r43.txt; `verificar()` comprueba que NADA sellado ha cambiado (codigo propio, codigo original importado, config, controles y LSTM, indices de evaluacion, entorno)."""
import sys, os, json, hashlib, platform
AQUI = 'C:/tscmp/ext_r43'; SUMAS = AQUI + '/SHA256SUMS_r43.txt'
PROPIOS = ['00_protocolo_r43.md', 'variantes_r43.py', 'humo_r43.py', 'entrenar_r43.py', 'repro_r43.py', 'evaluar_r43.py', 'preparar_r43.py', 'sellar_r43.py', 'decide_hilos_r43.py',
           'ejecutar_r43.sh', 'ejecutar_r43_tanda.sh', '03_entorno_r43.json', 'indices_evaluacion_r43.npy']
ORIGINALES = ['C:/tscmp/src/brazos.py', 'C:/tscmp/src/comparadores.py', 'C:/tscmp/src/todos_los_dias.py', 'C:/tscmp/codigo/cloud/tialif_2h.py', 'C:/tscmp/codigo/cloud/tiafix_atencion.py',
              'C:/tscmp/codigo/cloud/tia1s_modelo.py', 'C:/tscmp/codigo/cloud/h1min_tia.py', 'C:/tscmp/codigo/cloud/tialif_2h_pruebas_atencion.py', 'C:/datos_tslif/tia1s/modelo_1/config.json']
SEMS = [20261022, 20262022, 20263022, 20264022, 20265022]
CONTROLES = [f'C:/tscmp/out/todos/A_s{s}/{n}' for s in SEMS for n in ('pesos.pt', 'escalado.npz', 'filas_validacion.npy', 'FIN.json')] + [f'C:/tscmp/out/todos_comparadores/LSTM_s{s}/{n}' for s in SEMS for n in ('pesos.pt', 'FIN.json')]


def sha(f):
    h = hashlib.sha256()
    with open(f, 'rb') as a:
        for b in iter(lambda: a.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def lista():
    return [AQUI + '/' + f for f in PROPIOS] + ORIGINALES + CONTROLES


def entorno():
    import torch, numpy, sklearn
    json.dump({'python': platform.python_version(), 'torch': torch.__version__, 'numpy': numpy.__version__, 'sklearn': sklearn.__version__, 'so': platform.platform(), 'procesador': platform.processor()}, open(AQUI + '/03_entorno_r43.json', 'w'), indent=1)


def sellar():
    with open(SUMAS, 'w', encoding='utf-8') as o:
        for f in lista(): o.write(f'{sha(f)}  {f}\n')
    print('sellado', len(lista()), 'archivos ->', SUMAS, '| SHA del manifiesto:', sha(SUMAS))


def verificar(verbose=True):
    if not os.path.exists(SUMAS): print('SIN SELLO'); return False
    mal = []
    for l in open(SUMAS, encoding='utf-8'):
        h, f = l.rstrip('\n').split('  ', 1)
        if not os.path.exists(f) or sha(f) != h: mal.append(f)
    if verbose and mal: print('SELLO ROTO en:', mal)
    return not mal


if __name__ == '__main__':
    if sys.argv[1] == 'entorno': entorno()
    elif sys.argv[1] == 'sellar': sellar()
    else: sys.exit(0 if verificar() else 1)
