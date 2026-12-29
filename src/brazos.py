"""Brazos de la prueba de superioridad a 1 s (nombres reales):
  A  = TIA-LIF-MS            : red de neuronas TS-LIF CON atencion (la del proyecto, tia1s_modelo.hacer_red)
  S  = TS-LIF (base)         : la MISMA red con la atencion anulada (neuronas TS-LIF, mismo codificador y lectura)
  Sp = TS-LIF ampliada       : la base + un bloque denso por posicion con neuronas TS-LIF, en el lugar de la atencion y sin mezclar posiciones
                               (control de capacidad: parametros activos de A +-5 %)
"""
import sys
sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import torch
import torch.nn as nn
import tialif_2h as T2
import tiafix_atencion as TA
import tialif_2h_pruebas_atencion as PA
import tia1s_modelo as TM


class SinAtencion(PA.Nula):
    def proyectar(self):
        pass


class BloqueDensoPorPosicion(nn.Module):
    """Mismo tipo de bloque que la red de alimentacion del modelo (Linear -> TS-LIF -> Linear -> TS-LIF), puesto donde iria la atencion."""
    def __init__(self):
        super().__init__()
        self.w1, self.w2 = nn.Linear(T2.DM, T2.DFF), nn.Linear(T2.DFF, T2.DM)
        self.ts1, self.ts2 = (T2.TSLIF(1, a1=0.5, a2=0.5, vth=-2.0) for _ in range(2))

    def forward(self, s, diag=None):
        c1 = T2.lineal_t(self.w1, s); _, _, f1 = self.ts1(c1)
        c2 = T2.lineal_t(self.w2, f1); _, _, f2 = self.ts2(c2)
        return f2, [c1, c2], [self.ts1.schur(), self.ts2.schur()]

    def proyectar(self):
        pass


def hacer_red(brazo, T=32, C=10):
    if brazo == 'A':
        return TM.hacer_red(T, C)
    red = TA.RedTIAFix(C, T=T, enc_ln=True)
    red.attn = SinAtencion() if brazo == 'S' else BloqueDensoPorPosicion()
    return red


_orig_proy = T2.proyectar_schur
def _proyectar_schur(red):                 # solo afecta a los parametros de la atencion
    if hasattr(red.attn, 'schur_att'):
        _orig_proy(red)
T2.proyectar_schur = _proyectar_schur


def parametros(red):
    return sum(p.numel() for p in red.parameters() if p.requires_grad)


if __name__ == '__main__':
    n = {b: parametros(hacer_red(b)) for b in ('A', 'S', 'Sp')}
    print('parametros entrenables:', n)
    print('Sp / A = %.3f  (objetivo 0,95 - 1,05)' % (n['Sp'] / n['A']))
    print('DFF =', T2.DFF, '| DM =', T2.DM)
