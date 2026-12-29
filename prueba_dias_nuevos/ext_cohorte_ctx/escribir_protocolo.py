import hashlib, re, os
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest(); SEM = (20261022, 20262022, 20263022, 20264022, 20265022); O = 'C:/tscmp/out/'
p04 = open('C:/tscmp/repo_TS_LIF/protocolos/datos_nuevos/PROTOCOLO_COHORTE_NUEVA_04-12.md', encoding='utf-8').read(); p20 = open('C:/tscmp/ext_cohorte_a1/PROTOCOLO_COHORTE_A1_20-12.md', encoding='utf-8').read()
filas = []
for red, ruta, ref in (('CTX', 'ext_ctx/CTX', None), ('CTX-R', 'ext_ctx/CTX-R', None), ('A1', 'ext_r43/A1', p20), ('A0', 'todos/A', p04), ('LSTM (descriptiva)', 'todos_comparadores/LSTM', p20), ('GRU (descriptiva)', 'todos_comparadores/GRU', p20), ('LSTM36-P (descriptiva)', 'ext_ctx/LSTM36-P', None)):
    for s in SEM:
        h = sha(f'{O}{ruta}_s{s}/pesos.pt'); assert ref is None or h in ref, (red, s, 'no coincide con el protocolo anterior'); filas.append(f'| {red} | {s} | `C:\\tscmp\\out\\{ruta.replace("/", chr(92))}_s{s}` | {h} |')
cod = '\n'.join(f'- `{f}`: {sha(f)}' for f in ('C:/tscmp/ext_ctx/red_ctx.py', 'C:/tscmp/ext_ctx/cuantiles_ctx.npy', 'C:/tscmp/ext_ctx/entrenar_ctx.py', 'C:/tscmp/ext_ctx/SHA256SUMS_ctx.txt', 'C:/tscmp/out/ext_ctx/EVALUACION_final.json', 'C:/tscmp/ext_r43/variantes_r43.py', 'C:/tscmp/ext_r43/evaluar_r43.py', 'C:/tscmp/src/brazos.py', 'C:/tscmp/src/comparadores.py', 'C:/tscmp/out/todos/A_s20261022/escalado.npz', 'C:/tscmp/ext_cohorte_a1/PROTOCOLO_COHORTE_A1_20-12.md', 'C:/tscmp/repo_TS_LIF/protocolos/datos_nuevos/PROTOCOLO_COHORTE_NUEVA_04-12.md', 'C:/tscmp/out/ext_r43/DECISION_AUTOR_17-12.md', 'C:/tscmp/ext_cohorte_ctx/DECISION_AUTOR_22-12.md'))
t = open('C:/tscmp/ext_cohorte_ctx/plantilla.md', encoding='utf-8').read().replace('@@FILAS@@', '\n'.join(filas)).replace('@@CODIGO@@', cod)
open('C:/tscmp/ext_cohorte_ctx/PROTOCOLO_COHORTE_CTX_22-12.md', 'w', encoding='utf-8', newline='\n').write(t); print('escrito;', len(filas), 'huellas; A0, A1, LSTM y GRU coinciden con los protocolos anteriores')
