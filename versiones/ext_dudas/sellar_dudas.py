"""Huellas de las reglas, los programas, los datos de c3 y las predicciones ya guardadas. sellar_dudas.py = anotar (una vez)."""
import os, sys, time; sys.path[:0] = ['C:/tscmp/ext_memoria', 'C:/tscmp/ext_rg_tiempo']
import sellar_memoria as M1
sha = M1.sha; R, SUM, OP = 'C:/tscmp/ext_dudas/', 'C:/tscmp/ext_dudas/SHA256SUMS.txt', 'C:/tscmp/out/ext_pista/'
L = [R + f for f in ('00_reglas_dudas.md', 'redes_dudas.py', 'entrenar_dudas.py', 'evaluar_dudas.py', 'sellar_dudas.py', 'probar_dudas.py', 'lanzar_dudas.py', 'monedas_sin_elegir.py')] + ['C:/tscmp/ext_memoria/SHA256SUMS.txt'] + [f'C:/tscmp/out/ext_memoria/{x}' for x in ('pred_memoria.npz', 'EVALUACION_MEMORIA.json')] + ['C:/tscmp/ext_pista/monedas.py', OP + 'pred21_N3q20.npz', OP + 'EVALUACION_21.json'] + [f'{OP}N3q20_RG_s{s}.pt' for s in range(301, 306)]
def verificar():
    M1.verificar(); d = dict(reversed(l.rstrip('\n').split(' *')) for l in open(SUM, encoding='utf-8') if ' *' in l); assert set(d) == set(L); mal = [f for f in L if sha(f) != d[f]]; assert not mal, mal; return sha(SUM)
if __name__ == '__main__':
    assert not os.path.exists(SUM), 'ya anotado'; M1.verificar(); open(SUM, 'w', encoding='utf-8').write(time.strftime('# %d/%m/%Y %H:%M:%S hora de Perú\n') + ''.join(f'{sha(f)} *{f}\n' for f in L)); print('ANOTADO', len(L), 'archivos; huella', verificar())
