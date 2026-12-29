"""R53/R54: huella SHA-256 de los archivos de entrada (panel de 1 s) con fecha <= 2024-01-14 (la prueba, desde 2024-01-15, NO se incluye ni se lee).
`python hash_entrada_r53_r54.py generar` escribe entrada_hashes_r53_r54.txt (la huella queda sellada); `python hash_entrada_r53_r54.py verificar` la comprueba. Ejecutar con python -B -X utf8."""
import sys, os, glob, hashlib
AQUI = 'C:/tscmp/ext_r53_r54'; ARCH = AQUI + '/entrada_hashes_r53_r54.txt'; HASTA = '2024-01-14'


def archivos():
    out = []
    for d in ('C:/datos_tslif/seg_fase0', 'C:/datos_tslif/seg_impares'):
        out += [f.replace('\\', '/') for f in sorted(glob.glob(d + '/*.npz')) if os.path.basename(f)[:10] <= HASTA]
    return out


def sha(f):
    h = hashlib.sha256()
    with open(f, 'rb') as a:
        for b in iter(lambda: a.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


if __name__ == '__main__':
    fs = archivos()
    if sys.argv[1] == 'generar':
        with open(ARCH, 'w', encoding='utf-8') as o:
            for f in fs: o.write(f'{sha(f)}  {f}\n')
        print('huellas escritas:', len(fs), 'archivos <=', HASTA)
    else:
        esp = {}
        for l in open(ARCH, encoding='utf-8'):
            l = l.rstrip('\n')
            if l: h, f = l.split('  ', 1); esp[f] = h
        mal = [f for f in fs if esp.get(f) != sha(f)] + [f for f in esp if f not in set(fs)]
        print('ENTRADA_OK' if not mal and len(esp) == len(fs) and fs else f'ENTRADA_DISTINTA {mal[:5]}'); sys.exit(0 if not mal and len(esp) == len(fs) and fs else 1)
