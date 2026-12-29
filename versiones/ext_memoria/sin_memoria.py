"""RG y RG-S sin memoria (00_reglas_memoria.md). Mismo código, mismos parámetros y misma semilla que las originales. Solo cambia una cosa: el estado de las neuronas de las dos memorias vuelve a cero antes de cada paso.
RG-SM = RG sin memoria, con atención. RG-S-SM = RG-S sin memoria: ni memoria ni atención, solo el segundo actual y el último tramo de 100 ms."""
import sys; sys.path[:0] = ['C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
import torch, recurrente as RE, red_micro as RM, redes_rg

_ORIG = RE.rtslif


def paso_suelto(Ix, Gx, U, Ug, l0, td, ts):
    """Cada paso es una secuencia propia de longitud uno: nada pasa de un paso al siguiente (ni potencial, ni espigas, ni conexiones recurrentes)."""
    B, T, N = Ix.shape; return tuple(v.reshape(B, T, N) for v in _ORIG(Ix.reshape(B*T, 1, N), Gx.reshape(B*T, 1, N), U, Ug, l0, td, ts))


class _Sin:
    def forward(self, x, q):
        RE.rtslif = paso_suelto
        try: return super().forward(x, q)
        finally: RE.rtslif = _ORIG


class CapaSM(_Sin, RM.CapaRG): pass
class MemoriaSM(_Sin, redes_rg.Memoria): pass


def quitar(red, l0_igual=True):
    """Cambia la clase de las dos memorias. l0_igual: con el estado a cero, el olvido solo escala la entrada, y las neuronas lentas casi no responderían; todas empiezan en la mitad y se sigue aprendiendo."""
    for m in (red.ls, red.lr):
        m.__class__ = MemoriaSM if isinstance(m, redes_rg.Memoria) else CapaSM
        if l0_igual:
            with torch.no_grad(): m.l0.zero_()
    return red


RM.CATALOGO |= {'RG-SM': lambda q: quitar(RM.CATALOGO['RG'](q)), 'RG-S-SM': lambda q: quitar(RM.CATALOGO['RG-S'](q))}
