"""Huellas de todo lo que usa el protocolo de RG. `revisar`: dice que falta, no escribe nada. `escribir`: crea huellas_rg.txt solo si esta completo. No puntua nada."""
import sys, os, json, hashlib, glob
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest(); M, R = 'C:/tscmp/out/ext_micro', 'C:/tscmp/out/ext_rg_tesis'; falta, L = [], []
for red in ('RG', 'RG-S', 'RG-Sp', 'RG-R', 'RG-B', 'CS10', 'GRU2eg', 'LSTM2eg'):
    for s in range(101, 106):
        c = [d for d in (M, R) if os.path.exists(f'{d}/fin_{red}_s{s}.pt') and os.path.exists(f'{d}/fin_{red}_s{s}.json')]
        if len(c) != 1: falta.append(f'{red} {s} (carpetas: {len(c)})'); continue
        g = open(f'{c[0]}/log_fin_{red}_s{s}.txt', encoding='utf-8', errors='replace').read()
        if f'FIN {red} {s}' not in g or 'ep 60 ' not in g: falta.append(f'{red} {s} sin cierre de 60 epocas'); continue
        L += [f'{c[0]}/fin_{red}_s{s}.pt', f'{c[0]}/fin_{red}_s{s}.json']
for n in ('GBM4', 'GBM6', 'ET', 'LOG'):
    f = f'{R}/tab_{n}'
    if os.path.exists(f + '.json') and json.load(open(f + '.json', encoding='utf-8'))['sha'] == sha(f + '.joblib'): L += [f + '.joblib', f + '.json']
    else: falta.append('tabla ' + n)
P = 'C:/datos_tslif/micro_prep/'; L += sorted(f.replace('\\', '/') for d in ('ext_rg_tesis', 'ext_micro', 'ext_cs', 'ext_ctx', 'ext_n1') for f in glob.glob(f'C:/tscmp/{d}/*.py') + glob.glob(f'C:/tscmp/{d}/*.npy')) + [P + 'x21.json', P + 'fino2.json', P + 'filas_fin.npz', 'C:/tscmp/codigo/web_monitor/caos_vivo.py', 'C:/tscmp/ext_rg_tesis/01_plan_rg_principal.md']
L += ['C:/tscmp/codigo/cloud/tia1s_modelo.py']                                                      # el que importan de verdad los entrenamientos
print('completas', len(L), 'archivos | faltan', len(falta), falta)
if sys.argv[1] == 'escribir':
    assert not falta; F = 'C:/tscmp/borradores_23-12/huellas_rg.txt'; assert not os.path.exists(F); open(F, 'w', encoding='utf-8', newline='\n').write(''.join(f'{sha(f)}  {f}\n' for f in L)); print('escrito', F)
