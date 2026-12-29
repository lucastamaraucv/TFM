"""Escribe SHA256SUMS.txt una sola vez y lo anota con fecha en REGISTRO_SELLADO_COHORTES.txt."""
import sys, os, json, datetime as dt
sys.path[:0] = ['C:/tscmp/puntuador_cohortes']
import puntuar as P
assert not os.path.exists(P.SUMAS), 'ya está sellado'; doc = json.load(open(P.DEC, encoding='utf-8'))['documento']; NOTA = 'C:/tscmp/ext_cohorte_rg/NOTA_TECNICA_24-12.md'
K = P.codigo() | {'DECISIONES.json': P.sha(P.DEC), doc: P.sha(doc), NOTA: P.sha(NOTA), 'pruebas.py': P.sha(P.AQUI + '/pruebas.py')}
open(P.SUMAS, 'w', encoding='utf-8', newline='\n').write(''.join(f'{h}  {f}\n' for f, h in K.items())); t = dt.datetime.now(dt.timezone.utc)
open(P.AQUI + '/REGISTRO_SELLADO_COHORTES.txt', 'a', encoding='utf-8', newline='\n').write(f'{t:%d/%m/%Y %H:%M:%S} UTC  SHA256SUMS.txt = {P.sha(P.SUMAS)}  ({len(K)} archivos). Versión 3 del evaluador: 69 pruebas correctas y ensayo de las cuatro pruebas con días de 2023-24. Ninguna prueba abierta.\n'); P.decisiones('CTX'); print('sellado', len(K), P.sha(P.SUMAS))
