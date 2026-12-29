"""RG-LIF y RG-S-LIF: las memorias de RG y de RG-S con neuronas LIF de un solo compartimento. No modifica ext_micro ni ext_rg_tesis."""
import sys; sys.path[:0] = ['C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
import torch, recurrente as RE, red_micro as RM, redes_rg as RR
_ORIG = RE.rtslif; NPAR = {'RG-LIF': 57819, 'RG-S-LIF': 38945}


def lif(Ix, Gx, U, Ug, l0, td, ts):
    """Solo la dendrita. La mitad de U y Ug que sale del soma se anula, y sus salidas se sustituyen por las de la dendrita."""
    n = U.shape[0]; m = torch.cat([torch.ones(n, n), torch.zeros(n, n)], 1); D, _, sd, _, a = _ORIG(Ix, Gx, U*m, Ug*m, l0, td, ts); return D, D, sd, sd, a


def con_lif(clase):
    class Capa(clase):
        def forward(self, x, q):
            RE.rtslif = lif
            try: return super().forward(x, q)
            finally: RE.rtslif = _ORIG
    return Capa


CapaLIF, MemoriaLIF = con_lif(RM.CapaRG), con_lif(RR.Memoria)
def cambiar(r, C):
    for m in (r.ls, r.lr): m.__class__ = C
    return r
RM.CATALOGO |= {'RG-LIF': lambda q: cambiar(RM.CATALOGO['RG'](q), CapaLIF), 'RG-S-LIF': lambda q: cambiar(RM.CATALOGO['RG-S'](q), MemoriaLIF)}
