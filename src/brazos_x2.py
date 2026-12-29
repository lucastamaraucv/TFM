"""Brazos EXPLORATORIOS de escala doble (no forman parte de V2). Se duplican aproximadamente los parametros de la red con atencion
subiendo la dimension del modelo de 32 a 52 (DFF = 64 sin cambio; 4 cabezas, dk = 13).
  A2  = red con atencion a escala doble                       (23 002 parametros, 2,02 x los 11 382 de A)
  S2  = A2 con la atencion anulada                            (11 530 parametros; solo referencia)
  Sp2 = control de capacidad a la misma escala: S2 + bloque denso por posicion sin mezclar posiciones, con oculto H_SP = 109 para igualar los
        parametros de A2 (23 043 = 100,2 %)
No modifica brazos.py ni los archivos de V2: fija T2.DM y T2.DFF ANTES de construir la red (los modulos leen esas constantes al construirse)."""
import sys
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import torch.nn as nn
import brazos as BZ
import tialif_2h as T2
import tiafix_atencion as TA
import tia1s_modelo as TM
DM2, DFF2, H_SP = 52, 64, 109


class BloqueDensoH(nn.Module):
    """Igual que BZ.BloqueDensoPorPosicion pero con dimension oculta H_SP (para igualar parametros a la escala doble)."""
    def __init__(self, h=None):
        h = H_SP if h is None else h
        super().__init__()
        self.w1, self.w2 = nn.Linear(T2.DM, h), nn.Linear(h, T2.DM)
        self.ts1, self.ts2 = (T2.TSLIF(1, a1=0.5, a2=0.5, vth=-2.0) for _ in range(2))

    def forward(self, s, diag=None):
        c1 = T2.lineal_t(self.w1, s); _, _, f1 = self.ts1(c1)
        c2 = T2.lineal_t(self.w2, f1); _, _, f2 = self.ts2(c2)
        return f2, [c1, c2], [self.ts1.schur(), self.ts2.schur()]

    def proyectar(self):
        pass


_DEF0 = T2.AtencionTIA.__init__.__defaults__          # (d, H, Ts, A, T) enlazados al definir la clase con DM = 32


def _fijar_escala(dm, dff):
    """Fija las constantes del modulo y el valor por defecto de d en AtencionTIA (se enlaza al definir la clase, no al construir)."""
    T2.DM, T2.DFF = dm, dff
    T2.AtencionTIA.__init__.__defaults__ = (dm,) + _DEF0[1:]


def hacer_red(brazo, T=32, C=10):
    if brazo in ('A2', 'S2', 'Sp2'):
        _fijar_escala(DM2, DFF2)
        if brazo == 'A2':
            return TM.hacer_red(T, C)
        red = TA.RedTIAFix(C, T=T, enc_ln=True)
        red.attn = BZ.SinAtencion() if brazo == 'S2' else BloqueDensoH()
        return red
    _fijar_escala(32, 64)
    return BZ.hacer_red(brazo, T, C)


parametros = BZ.parametros

if __name__ == '__main__':
    n = {b: parametros(hacer_red(b)) for b in ('A', 'S', 'Sp', 'A2', 'S2', 'Sp2')}
    print('parametros entrenables:', n)
    print('A2/A = %.3f | Sp2/A2 = %.3f (objetivo 0,95-1,05) | DM, DFF actuales:' % (n['A2'] / n['A'], n['Sp2'] / n['A2']), T2.DM, T2.DFF)
    import torch
    for b in ('A2', 'Sp2'):
        r = hacer_red(b); r.eval(); x = torch.randn(3, 32, 10); y = r(x); y.sum().backward(); print(b, 'logit', tuple(y.shape), 'gradiente OK:', all(p.grad is not None for p in r.parameters() if p.requires_grad))
