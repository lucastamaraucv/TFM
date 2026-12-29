"""Lanzador de las candidatas del plan B (K, J, H′) SOBRE la base ganadora del cribado plantado (ULT o ULT_MAGG con tope de épocas), para que
cada candidata sea UN solo cambio frente a esa base (BORRADOR para revisión; BLOQUEADO hasta su aprobación: PLANB_APROBADO=1).
- Arquitecturas (code/cloud/tiafix_planb.py, controles OK): K = 2 cabezas × d_k 16 (hacer_red_K); J = Q/K desde la corriente continua
  (hacer_red_J); Hp = entrada [ReLU(x), ReLU(−x)] en vez del par sigmoid (hacer_red_Hp).
- Base: 'ULT' (pérdida en la última posición) o 'ULT_MAGG' (+ log(1 + |x|) estandarizado), como tiafix_mejora2.entrenar; tope de épocas como
  argumento (paciencia 3 y criterio de parada iguales).
- Brazos pareados: K y J no tocan nada fuera de la atención, así que su MS_SIN ES el MS_SIN de la base (no se reentrena: se reutiliza el de
  tiafix_mejora2 con la misma semilla, base y tope). Hp cambia la entrada, así que necesita su propio MS_SIN.
- Plantado: misma tarea, conjunto y bloque que tiafix_mejora2 (tiafix_plantado.CONJ/BB, regla 1, q = 1); salida logs_cloud/tiafix/planb/.
  Real: tiafix_real.entrenar con los datos reales; salida logs_cloud/tiafix/planb_real/.
- TR.hacer_red se sustituye por la constructora de la candidata; como las constructoras llaman a su vez a TR.hacer_red (la original) para MS_SIN
  y para la red de partida, la original se restaura durante cada construcción (try/finally).
Uso: python tiafix_planb_correr.py control | control_recarga
     python tiafix_planb_correr.py plantado <K|J|Hp> <ULT|ULT_MAGG> <epocas> <semilla> <MS|MS_SIN>
     python tiafix_planb_correr.py real <K|J|Hp> <ULT|ULT_MAGG> <epocas> <C|D> <bb> <semilla> <MS|MS_SIN>"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI); sys.path.insert(0, os.path.join(AQUI, '..'))
import tialif_2h as T2                                                                            # importa recursos antes que numpy
from rutas import RAIZ
import h1min_tia as HT
import tiafix_real as TR
import tiafix_mejora as MJ
import tiafix_mejora2 as M2
import tiafix_planb as PB

CONSTR = {'K': PB.hacer_red_K, 'J': PB.hacer_red_J, 'Hp': PB.hacer_red_Hp}; PROPIO_SIN = {'Hp'}
DIR_P, DIR_R = RAIZ + '/logs_cloud/tiafix/planb', RAIZ + '/logs_cloud/tiafix/planb_real'


def instalar(arq):
    """Sustituye TR.hacer_red por la constructora de la candidata (la original queda restaurada mientras se construye)."""
    orig = TR.hacer_red; f = CONSTR[arq]
    def hr(variante, C):
        TR.hacer_red = orig
        try: return f(variante, C)
        finally: TR.hacer_red = hr
    TR.hacer_red = hr; return orig


def preparar(base, epocas, datos):
    HT.datos = datos; HT.perdida_mascara = MJ.solo_ultima
    if base == 'ULT_MAGG': HT.datos = M2.con_magnitud_general(HT.datos)
    elif base != 'ULT': raise ValueError(base)
    HT.MAX_EP_MIN = int(epocas)


def plantado(arq, base, epocas, semilla, brazo):
    import tiafix_plantado as PL
    if brazo == 'MS_SIN' and arq not in PROPIO_SIN: raise SystemExit(f'{arq} no cambia MS_SIN: usar mj2_{base}_e{epocas}_r1_q1_MS_SIN_{semilla}.npz de tiafix_mejora2')
    os.makedirs(DIR_P, exist_ok=True); fin = os.path.join(DIR_P, f'pb_{arq}_{base}_e{epocas}_{brazo}_{semilla}.npz'); tmp = fin[:-4] + '_tmp.npz'
    if os.path.exists(fin): print('ya existe', fin, flush=True); return
    preparar(base, epocas, MJ.datos_regla(1, 1.0)); instalar(arq); print('PLANB', arq, base, 'epocas', epocas, 'semilla', semilla, brazo, flush=True)
    TR.entrenar(PL.CONJ, PL.BB, int(semilla), brazo, tmp)
    os.replace(tmp[:-4] + '_pesos.pt', fin[:-4] + '_pesos.pt'); os.replace(tmp, fin); print('FIN_PLANB', os.path.basename(fin), flush=True)


def real(arq, base, epocas, conj, bb, semilla, brazo):
    if brazo == 'MS_SIN' and arq not in PROPIO_SIN: raise SystemExit(f'{arq} no cambia MS_SIN: usar el MS_SIN de la base en real_candidata')
    os.makedirs(DIR_R, exist_ok=True); fin = os.path.join(DIR_R, f'pb_{arq}_{base}_e{epocas}_{conj}_b{bb}_{brazo}_{semilla}.npz'); tmp = fin[:-4] + '_tmp.npz'
    if os.path.exists(fin): print('ya existe', fin, flush=True); return
    preparar(base, epocas, HT.datos); instalar(arq); print('PLANB_REAL', arq, base, 'epocas', epocas, conj, bb, semilla, brazo, flush=True)
    TR.entrenar(conj, int(bb), int(semilla), brazo, tmp)
    os.replace(tmp[:-4] + '_pesos.pt', fin[:-4] + '_pesos.pt'); os.replace(tmp, fin); print('FIN_PLANB_REAL', os.path.basename(fin), flush=True)


def control():
    """Con C = 32 (base ULT_MAGG): (1) la red que construye tiafix_real con la candidata instalada es la de la candidata (K: 2 cabezas; J: Q/K
    desde la corriente; Hp: entrada ReLU); (2) TR.hacer_red sigue siendo la sustituta después de construir (la original solo durante); (3) con K y
    J, MS_SIN es bit a bit el MS_SIN original con la misma semilla; (4) desinstalar devuelve la original."""
    import torch
    for arq in ('K', 'J', 'Hp'):
        orig = TR.hacer_red; torch.manual_seed(3); s0 = orig('MS_SIN', 32).state_dict(); hr = None
        try:
            instalar(arq); hr = TR.hacer_red; torch.manual_seed(3); red = TR.hacer_red('MS', 32); assert TR.hacer_red is hr, 'sustituta perdida'
            if arq == 'K': assert red.attn.H == 2 and red.attn.dk == 16
            if arq == 'J': assert red.qk == 'corriente'
            if arq == 'Hp': assert type(red.in_proj).__name__ == '_InProjHp'
            torch.manual_seed(3); rs = TR.hacer_red('MS_SIN', 32)
            if arq in ('K', 'J'): assert all(torch.equal(a, b) for a, b in zip(s0.values(), rs.state_dict().values())), f'{arq}: MS_SIN distinto del original'
            x = torch.randn(2, HT.T_MIN, 32)
            with torch.no_grad(): assert torch.isfinite(red.todo(x)[0]).all() and torch.isfinite(rs.todo(x)[0]).all()
        finally:
            TR.hacer_red = orig
        assert TR.hacer_red is orig
    print('CONTROL_PLANB_CORRER_OK: K/J/Hp instalados en tiafix_real.hacer_red (C = 32), MS_SIN de K y J = original bit a bit, restauración OK', flush=True)



def control_recarga():
    """revisión r329 Q2 («exigir reproducción de atención/predicciones con corriente, MAGG y H = 2 antes de interpretar sondas»), sin entrenar: para
    K, J y Hp con C = 32 (MAGG), una red con pesos perturbados (como si estuviera entrenada) se guarda con state_dict y se carga en una red NUEVA
    construida por la misma constructora con OTRA semilla; las predicciones, la atención guardada de la última fila (MS) y la salida de MS_SIN
    (Hp) deben ser idénticas bit a bit. Comprueba recarga con la constructora específica; arquitectura, qk y envoltorios deben registrarse aparte
    del state_dict (revisión r330)."""
    import torch
    x = torch.randn(4, HT.T_MIN, 32)
    for arq in ('K', 'J', 'Hp'):
        orig = TR.hacer_red
        try:
            instalar(arq)
            for brazo in (('MS', 'MS_SIN') if arq in PROPIO_SIN else ('MS',)):
                torch.manual_seed(1); r1 = TR.hacer_red(brazo, 32)
                with torch.no_grad():
                    for q in r1.parameters(): q.add_(0.05 * torch.randn_like(q))
                torch.manual_seed(999); r2 = TR.hacer_red(brazo, 32); r2.load_state_dict(r1.state_dict()); r1.eval(); r2.eval()
                if brazo == 'MS':
                    for r in (r1, r2): r.attn.guardar = True
                with torch.no_grad(): o1, o2 = r1(x), r2(x)
                assert torch.equal(o1, o2), f'{arq} {brazo}: las predicciones no se reproducen al recargar'
                if brazo == 'MS': assert torch.equal(r1.attn.a_guardada, r2.attn.a_guardada), f'{arq}: la atención no se reproduce al recargar'
        finally:
            TR.hacer_red = orig
    print('CONTROL_PLANB_RECARGA_OK: K, J y Hp (C = 32) reproducen predicciones y atención bit a bit al recargar los pesos en una red nueva', flush=True)


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'control': control(); raise SystemExit
    if a == 'control_recarga': control_recarga(); raise SystemExit
    if os.environ.get('PLANB_APROBADO') != '1': raise SystemExit('BLOQUEADO: entrenar candidatas del plan B requiere la aprobación de revisión (PLANB_APROBADO=1)')
    if a == 'plantado': plantado(*sys.argv[2:7])
    elif a == 'real': real(*sys.argv[2:9])
    else: raise ValueError(a)
