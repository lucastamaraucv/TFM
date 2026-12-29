"""Pone Windows en «Mejor rendimiento» mientras quedan runs, con cargador y con batería, y al terminar devuelve los modos que tenía. Pedido por el autor el 25/12 («usa todo el poder de mi procesador»)."""
import os, time, subprocess, winreg, psutil
MAX, FINES = 'ded574b5-45a0-4f42-8737-46345c09c238', ('C:/tscmp/out/ext_neurona/EVALUACION_NEURONA.json', 'C:/tscmp/out/ext_r64_ar/EVALUACION_R64.json'); log = lambda *s: print(time.strftime('%d/%m %H:%M:%S'), *s, flush=True)
ANT = {'Ac': '961cc777-2547-4f9d-8174-7d86181b8a7a', 'Dc': '961cc777-2547-4f9d-8174-7d86181b8a7a'}      # leídos el 25/12 a las 13:23, antes de tocar nada
def modo(f):
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes') as k: return winreg.QueryValueEx(k, f'ActiveOverlay{f}PowerScheme')[0]
def pon(g): return subprocess.run(['powercfg', '/overlaysetactive', g]).returncode
fuente = lambda: 'Ac' if psutil.sensors_battery().power_plugged else 'Dc'                  # el modo solo se puede cambiar para la fuente en uso
while not all(os.path.exists(f) for f in FINES) and not os.path.exists('C:/tscmp/ext_neurona/ALTO_POTENCIA'):
    f = fuente()
    if modo(f) != MAX: log('mejor rendimiento', f, 'código', pon(MAX), modo(f))
    time.sleep(20)
while any(modo(f) != ANT[f] for f in ANT):
    f = fuente()
    if modo(f) != ANT[f]: log('modo devuelto', f, 'código', pon(ANT[f]), modo(f))
    time.sleep(20)
log('FIN: los dos modos quedaron como estaban')
