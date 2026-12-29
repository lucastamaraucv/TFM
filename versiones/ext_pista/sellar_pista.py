"""Huellas de las reglas, los programas y los datos. Uso: sellar_pista.py anotar   (una sola vez y solo con la aprobación del autor)"""
import hashlib, os, sys, time
if not __debug__: raise SystemExit('Prohibido ejecutar con optimización')
sys.path.insert(0, 'C:/tscmp/ext_rg_tiempo'); import sellar_tiempo as ST
R = 'C:/tscmp/ext_pista/'; SUM = R + 'SHA256SUMS.txt'; L = [R + f for f in ('00_protocolo_pista.md', 'monedas.py', 'comprobar.py', 'entrenar_pista.py', 'evaluar_pista.py', 'lanzar_pista.py', 'sellar_pista.py')] + [f for f in ST.COD if not f.startswith(ST.R)] + ST.DC('c3') + ['C:/tscmp/out/ext_rg_tiempo/pred_c3.npz']
def anotadas(): return dict(reversed(l.rstrip('\n').split(' *')) for l in open(SUM, encoding='utf-8') if ' *' in l)
def verificar(): assert os.path.exists(SUM), 'las reglas todavía no están fijadas'; d = anotadas(); assert set(d) == set(L); mal = [f for f in L if ST.sha(f) != d[f]]; assert not mal, mal; return ST.sha(SUM)
if __name__ == '__main__':
    assert sys.argv[1:] == ['anotar'] and not os.path.exists(SUM); x = time.strftime('# %d/%m/%Y %H:%M:%S hora de Perú\n') + ''.join(f'{ST.sha(f)} *{f}\n' for f in L); open(SUM, 'w', encoding='utf-8').write(x); print('FIJADO', len(L), 'archivos', verificar())
