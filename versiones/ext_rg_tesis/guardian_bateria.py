"""Pausa SOLO mis entrenamientos si la bateria llega al 20 % sin cargador y los reanuda al enchufar. No toca grabadores, web ni programas de otras sesiones."""
import time, os, psutil
MIOS = ('entrenar_rg.py', 'entrenar_rg2.py', 'tabulares_rg.py', 'entrenar_ctrl.py', 'evaluar_ctrl.py', 'dependencia_rg3.py', 'tesis100.py', 'evaluar_tesis100.py'); log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)
def mios():
    for p in psutil.process_iter(['name', 'cmdline']):
        c = p.info['cmdline'] or []
        if (p.info['name'] or '').lower() == 'python.exe' and any(os.path.basename(a) in MIOS for a in c[1:]): yield p
def cada(accion):
    n = 0
    for p in mios():
        try: getattr(p, accion)(); n += 1
        except psutil.Error as e: log('aviso', p.pid, e)
    return n
pausa, ant = False, None
while not os.path.exists('C:/tscmp/out/ext_tesis100/EVALUACION_todas.json'):
    b = psutil.sensors_battery()
    if b.power_plugged != ant: log('enchufada' if b.power_plugged else 'desenchufada', b.percent, '%'); ant = b.power_plugged
    if pausa and b.power_plugged: log('REANUDADOS', cada('resume')); pausa = False
    elif not b.power_plugged and b.percent <= 20 and not pausa: log('PAUSADOS', cada('suspend'), 'a', b.percent, '%'); pausa = True
    time.sleep(15)
log('FIN_GUARDIAN')
