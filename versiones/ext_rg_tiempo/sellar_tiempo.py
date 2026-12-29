"""Huellas del protocolo, los programas y los datos. sellar_tiempo.py = anotar (una vez); verificar(corte) = programas y datos de ese corte; verificar() = todo."""
import hashlib, os, sys, time
if not __debug__: raise SystemExit('Prohibido ejecutar con optimización')
R, T, DAT = 'C:/tscmp/ext_rg_tiempo/', 'C:/tscmp/', ('filas_fin.npz', 'X21.npy', 'fino2.npy', 'qf.npy')
COD = [R + f for f in ('00_protocolo_tiempo.md', 'preparar_corte.py', 'prueba_preparar.py', 'entrenar_corte.py', 'evaluar_tiempo.py', 'sellar_tiempo.py')] + [T + f for f in ('codigo/web_monitor/caos_vivo.py codigo/cloud/h1min_tia.py codigo/cloud/recursos.py codigo/cloud/rutas.py codigo/cloud/tia1s_modelo.py codigo/cloud/tiafix_atencion.py codigo/cloud/tialif_2h.py codigo/cloud/tialif_variantes.py codigo/cloud/tslif_dh2.py codigo/cloud/tslif_puro.py codigo/cloud/tslif_v2.py ext_cs/comun_cs.py ext_cs/entrenar_cs.py ext_cs/evaluar_cs.py ext_cs/red_cs.py ext_cs/sellar_cs.py ext_ctx/entrenar_ctx.py ext_ctx/red_ctx.py ext_ctx/sellar_ctx.py ext_micro/datos_micro.py ext_micro/entrenar_micro.py ext_micro/preparar_fino2.py ext_micro/preparar_micro.py ext_micro/preparar_seg.py ext_micro/rapido.py ext_micro/recurrente.py ext_micro/gru_rapida.py ext_micro/red_micro.py ext_n1/red_n1.py ext_r43/entrenar_r43.py ext_r43/evaluar_r43.py ext_r43/sellar_r43.py ext_r43/variantes_r43.py ext_r53_r54/variantes_r53_r54.py ext_r77_pg1/entrenar_r77.py ext_r77_pg1/sellar_r77.py ext_r77_pg1/variantes_r77.py ext_rg_tesis/redes_rg.py ext_rg_tesis/redes_rg2.py src/brazos.py src/comparadores.py').split()]
DC = lambda c: [f'C:/datos_tslif/micro_corte/{c}/{f}' for f in DAT]; L = COD + [f for c in ('c1', 'c2', 'c3') for f in DC(c)]; SUM = R + 'SHA256SUMS.txt'
def sha(f):
    h = hashlib.sha256()
    with open(f, 'rb') as g:
        while b := g.read(1 << 24): h.update(b)
    return h.hexdigest()
def anotadas(): return dict(reversed(l.rstrip('\n').split(' *')) for l in open(SUM, encoding='utf-8') if ' *' in l)
def verificar(c=None):
    d = anotadas(); assert set(d) == set(L); mal = [f for f in (L if c is None else COD + DC(c)) if sha(f) != d[f]]; assert not mal, mal; return sha(SUM)
if __name__ == '__main__':
    assert not os.path.exists(SUM), 'ya anotado'; x = time.strftime('# %d/%m/%Y %H:%M:%S hora de Perú\n') + ''.join(f'{sha(f)} *{f}\n' for f in L); open(SUM, 'w', encoding='utf-8').write(x); print('ANOTADO', len(L), 'archivos; huella del manifiesto', verificar())
