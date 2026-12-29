"""Paso 3 - Entrenar MS_SIN (la red con atencion SIN atencion = neuronas TS-LIF + codificador + lectura, atencion anulada) con la tuberia EXACTA del modelo 1.

Unico cambio respecto de tia1s_modelo.entrenar_modelo: hacer_red devuelve RedTIAFix(enc_ln=True) con la atencion sustituida por PA.Nula() (la misma que el brazo R_SIN/MS_SIN
del proyecto) y proyectar() sin efecto. Datos: panel npz local (fuente 'npz'). Semilla y parametros = los del modelo 1.
"""
import sys, os, json, time
sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import tia1s_modelo as TM
import tiafix_atencion as TA
import tialif_2h_pruebas_atencion as PA

class NulaSinProyeccion(PA.Nula):
    def proyectar(self):
        pass

def hacer_red_sin_atencion(T, C=len(TM.RASGOS)):
    red = TA.RedTIAFix(C, T=T, enc_ln=True)
    red.attn = NulaSinProyeccion()
    return red

TM.hacer_red = hacer_red_sin_atencion

import tialif_2h as T2
_proy_orig = T2.proyectar_schur
def _proyectar_schur(red):                  # la proyeccion solo afecta a los parametros de la atencion: sin atencion no hay nada que proyectar
    if isinstance(red.attn, PA.Nula): return
    _proy_orig(red)
T2.proyectar_schur = _proyectar_schur

semilla = int(sys.argv[1]) if len(sys.argv) > 1 else 20261022
hilos = int(sys.argv[2]) if len(sys.argv) > 2 else 7
cfg1 = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8'))['parametros']
epocas_extra = int(sys.argv[3]) if len(sys.argv) > 3 else None          # p. ej. 24 para entrenar hasta converger
presupuesto_extra = float(sys.argv[4]) if len(sys.argv) > 4 else None
etiqueta = sys.argv[5] if len(sys.argv) > 5 else ''
par = {**cfg1, 'fuente': 'npz', 'hilos': hilos, 'semilla': semilla}
if epocas_extra: par['epocas'] = epocas_extra
if presupuesto_extra: par['presupuesto_min'] = presupuesto_extra
print('parametros:', {k: par[k] for k in ('dias', 'epocas', 'T', 'ventanas', 'lote', 'semilla', 'hilos', 'presupuesto_min', 'paciencia')}, flush=True)
log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)
prog = lambda *a, **k: None
salida = f'C:/tscmp/out/ms_sin_s{semilla}{etiqueta}'
sal, met, _ = TM.entrenar_modelo(par, log, prog, salida=salida, registrar=False)
print('FIN paso 3', sal, json.dumps({k: met[k] for k in ('auc_prueba', 'auc_et', 'auc_logistica', 'auc_obi', 'mejor_epoca', 'epocas_hechas', 'tiempo_entreno_s')}), flush=True)
