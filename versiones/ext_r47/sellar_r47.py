"""R47: sellado SHA-256. `python sellar_r47.py sellar` escribe SHA256SUMS_r47.txt; `verificar()` exige que el manifiesto contenga EXACTAMENTE la lista esperada (sin entradas de mas, de menos ni duplicadas) y que ningun archivo haya cambiado
(codigo propio, codigo R43 importado, codigo original, config, controles A y LSTM, indices de evaluacion y huellas de los archivos de entrada)."""
import sys, os, json, hashlib, platform
sys.path[:0] = ['C:/tscmp/ext_r43']
import sellar_r43 as S43
AQUI = 'C:/tscmp/ext_r47'; SUMAS = AQUI + '/SHA256SUMS_r47.txt'
PROPIOS = ['00_protocolo_r47.md', 'variantes_r47.py', 'humo_r47.py', 'entrenar_r47.py', 'evaluar_r47.py', 'sellar_r47.py', 'hash_entrada_r47.py', 'entrada_hashes_r47.txt', 'hay_r43.ps1', 'hay_activos_r46_r47.ps1', 'cadena_r47_r46.sh', 'ejecutar_r47.sh', 'ejecutar_r47_tanda.sh', '03_entorno_r47.json']
DE_R43 = ['C:/tscmp/ext_r43/' + f for f in ('variantes_r43.py', 'entrenar_r43.py', 'evaluar_r43.py', 'sellar_r43.py', 'indices_evaluacion_r43.npy', '00_protocolo_r43.md')]
sha = S43.sha


def lista():
    return [AQUI + '/' + f for f in PROPIOS] + DE_R43 + S43.ORIGINALES + S43.CONTROLES


def entorno():
    import torch, numpy, sklearn
    json.dump({'python': platform.python_version(), 'torch': torch.__version__, 'numpy': numpy.__version__, 'sklearn': sklearn.__version__, 'so': platform.platform(), 'procesador': platform.processor()}, open(AQUI + '/03_entorno_r47.json', 'w', encoding='utf-8'), indent=1)


def sellar():
    esp = lista(); assert len(esp) == len(set(esp)), 'lista con duplicados'
    with open(SUMAS, 'w', encoding='utf-8') as o:
        for f in esp: o.write(f'{sha(f)}  {f}\n')
    print('sellado', len(esp), 'archivos ->', SUMAS, '| SHA del manifiesto:', sha(SUMAS))


def verificar(verbose=True):
    if not os.path.exists(SUMAS): print('SIN SELLO'); return False
    mal, vistos = [], []
    for l in open(SUMAS, encoding='utf-8'):
        l = l.rstrip('\n')
        if not l: continue
        try: h, f = l.split('  ', 1)
        except ValueError: mal.append('LINEA MAL FORMADA: ' + l[:80]); continue
        vistos.append(f)
        if not os.path.exists(f) or sha(f) != h: mal.append(f)
    esp = lista()
    if len(vistos) != len(set(vistos)): mal.append('MANIFIESTO CON DUPLICADOS')
    if set(vistos) != set(esp): mal.append(f'MANIFIESTO DISTINTO DE LA LISTA ESPERADA (faltan {sorted(set(esp) - set(vistos))[:3]}, sobran {sorted(set(vistos) - set(esp))[:3]})')
    if not vistos: mal.append('MANIFIESTO VACIO')
    if verbose and mal: print('SELLO ROTO en:', mal)
    return not mal


if __name__ == '__main__':
    if sys.argv[1] == 'entorno': entorno()
    elif sys.argv[1] == 'sellar': sellar()
    else: sys.exit(0 if verificar() else 1)
