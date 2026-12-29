"""Huellas de las reglas, los programas, los datos de c3 y las predicciones ya guardadas. sellar_memoria.py = anotar (una vez)."""
import os, sys, time; sys.path[:0] = ['C:/tscmp/ext_rg_tiempo']
import sellar_tiempo as ST
sha = ST.sha; R, SUM = 'C:/tscmp/ext_memoria/', 'C:/tscmp/ext_memoria/SHA256SUMS.txt'
L = [R + f for f in ('00_reglas_memoria.md', 'sin_memoria.py', 'entrenar_memoria.py', 'evaluar_memoria.py', 'sellar_memoria.py', 'probar_memoria.py', 'mide_inicio.py', 'lanzar_memoria.py')] + ['C:/tscmp/ext_rg_tesis/redes_rg.py', 'C:/tscmp/ext_rg_tiempo/SHA256SUMS.txt'] + [f'C:/tscmp/out/ext_rg_tiempo/{x}' for x in ('pred_c3.npz', 'EVALUACION_TIEMPO.json')]
def verificar():
    ST.verificar('c3'); d = dict(reversed(l.rstrip('\n').split(' *')) for l in open(SUM, encoding='utf-8') if ' *' in l); assert set(d) == set(L); mal = [f for f in L if sha(f) != d[f]]; assert not mal, mal; return sha(SUM)
if __name__ == '__main__':
    assert not os.path.exists(SUM), 'ya anotado'; ST.verificar('c3'); open(SUM, 'w', encoding='utf-8').write(time.strftime('# %d/%m/%Y %H:%M:%S hora de Perú\n') + ''.join(f'{sha(f)} *{f}\n' for f in L)); print('ANOTADO', len(L), 'archivos; huella', verificar())
