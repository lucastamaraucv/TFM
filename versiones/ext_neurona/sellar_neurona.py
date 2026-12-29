"""Huellas de las reglas, los programas, los datos de c3 y las predicciones ya guardadas. sellar_neurona.py = anotar (una vez)."""
import os, sys, time; sys.path[:0] = ['C:/tscmp/ext_memoria', 'C:/tscmp/ext_rg_tiempo']
import sellar_memoria as M1
sha = M1.sha; R, SUM = 'C:/tscmp/ext_neurona/', 'C:/tscmp/ext_neurona/SHA256SUMS.txt'
L = [R + f for f in ('00_reglas_neurona.md', 'redes_neurona.py', 'entrenar_neurona.py', 'evaluar_neurona.py', 'sellar_neurona.py', 'probar_neurona.py', 'lanzar_neurona.py')] + ['C:/tscmp/ext_memoria/SHA256SUMS.txt', 'C:/tscmp/out/ext_rg_tiempo/pred_c3.npz', 'C:/tscmp/out/ext_rg_tiempo/EVALUACION_TIEMPO.json', 'C:/tscmp/ext_rg_tesis/redes_rg.py', 'C:/tscmp/ext_micro/recurrente.py', 'C:/tscmp/ext_micro/red_micro.py', 'C:/tscmp/ext_micro/entrenar_micro.py']
def verificar():
    M1.verificar(); d = dict(reversed(l.rstrip('\n').split(' *')) for l in open(SUM, encoding='utf-8') if ' *' in l); assert set(d) == set(L); mal = [f for f in L if sha(f) != d[f]]; assert not mal, mal; return sha(SUM)
if __name__ == '__main__':
    assert not os.path.exists(SUM), 'ya anotado'; M1.verificar(); open(SUM, 'w', encoding='utf-8').write(time.strftime('# %d/%m/%Y %H:%M:%S hora de Perú\n') + ''.join(f'{sha(f)} *{f}\n' for f in L)); print('ANOTADO', len(L), 'archivos; huella', verificar())
