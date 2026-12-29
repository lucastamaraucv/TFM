"""R46 (18/12/2026): red A16 = la red A (R43 A0) con 16 cabezas de atencion (dk = 2) y DM = 32. Archivo NUEVO: no edita variantes_r43.py ni ningun archivo original.
Solo cambia el numero de cabezas: se fija T2.NH = 16 y los valores por defecto de AtencionTIA ANTES de construir la red (mismo mecanismo que el barrido de cabezas del banco sintetico).
Aviso: fijar16() cambia el estado global del modulo tialif_2h; restaurar4() lo devuelve a los valores ORIGINALES (comprobados al importar). Las comprobaciones criticas lanzan excepciones (no assert)."""
import sys
sys.path[:0] = ['C:/tscmp/ext_r43', 'C:/tscmp/src', 'C:/tscmp/codigo/cloud', 'C:/tscmp/codigo/web_monitor']
import variantes_r43 as V43
import tialif_2h as T2

VARIANTES = ('A16',)
PARAMETROS = {'A0': 11382, 'A16': 12702}
_DEF4 = T2.AtencionTIA.__init__.__defaults__          # (DM, NH, TS, ATT, T_CTX) tal como estan al importar
if not (T2.NH == 4 and T2.DM == 32 and _DEF4 == (32, 4, T2.TS, T2.ATT, T2.T_CTX)):
    raise RuntimeError(f'estado inicial de tialif_2h inesperado: NH={T2.NH} DM={T2.DM} defaults={_DEF4}')


def exigir(cond, msg):
    if not cond: raise RuntimeError(msg)


def fijar16():
    T2.NH = 16; T2.AtencionTIA.__init__.__defaults__ = (T2.DM, 16, T2.TS, T2.ATT, T2.T_CTX)


def restaurar4():
    T2.NH = 4; T2.AtencionTIA.__init__.__defaults__ = _DEF4


def verificar_arquitectura(red, variante):
    """Comprueba cabezas, dk, DM, numero de modulos por cabeza y parametros totales; lanza RuntimeError si algo no cuadra."""
    esp_h = 16 if variante == 'A16' else 4; a = red.attn
    exigir(a.H == esp_h and a.dk == 32 // esp_h and a.H * a.dk == T2.DM == 32, f'{variante}: H={a.H} dk={a.dk} DM={T2.DM}')
    exigir(len(a.w_q) == esp_h and len(a.w_k) == esp_h and len(a.w_v) == esp_h, f'{variante}: modulos por cabeza distintos de {esp_h}')
    exigir(parametros(red) == PARAMETROS[variante], f'{variante}: parametros {parametros(red)} != {PARAMETROS[variante]}')


def hacer_red(variante, T=32, C=10):
    exigir(variante in VARIANTES + ('A0',), f'variante desconocida {variante}')
    if variante == 'A16':
        fijar16(); red = V43.hacer_red('A0', T=T, C=C)
    else:
        restaurar4(); red = V43.hacer_red('A0', T=T, C=C)
    verificar_arquitectura(red, variante)
    return red


def parametros(red):
    return V43.parametros(red)
