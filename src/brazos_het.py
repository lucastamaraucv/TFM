"""Brazo exploratorio Sh = TS-LIF base (S) con neuronas HETEROGENEAS: cada canal de cada capa TS-LIF tiene sus propios coeficientes
(alpha1, alpha2, beta2, gamma1, gamma2, umbrales, kappa) en lugar de un escalar compartido. Basado en la idea de heterogeneidad por neurona de DH-LIF
(Zheng et al., 2024; repositorio: code/snn_modules/heterogeneous_params.py, distribuciones iniciales diversas de alpha en el espacio logit).
NO modifica brazos.py ni la red de V2: construye S y sustituye sus 4 neuronas TS-LIF (ts_embed 32 canales, ts_ff1 64, ts_ff2 32, ts_res 32).
Inicializacion: la media de cada coeficiente es la de S; se anade ruido gaussiano en el espacio logit a alpha1 y alpha2 (sigma = SIG_ALPHA) y al umbral (SIG_VTH),
con semilla fija por brazo. Todos los coeficientes siguen siendo entrenables por canal. Etiqueta: EXPLORATORIO (no forma parte de V2)."""
import sys
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import torch
import torch.nn as nn
import brazos as BZ
import tialif_2h as T2
SIG_ALPHA, SIG_VTH = 1.0, 0.3


class TSLIFHet(T2.TSLIF):
    """TS-LIF con coeficientes por canal. c: [B, T, nch, Ts] (el canal esta en la dimension 2)."""
    def __init__(self, nch, a1=0.95, a2=0.05, vth=0.0, semilla=0):
        super().__init__(nh=nch, a1=a1, a2=a2, vth=vth)
        g = torch.Generator().manual_seed(semilla)
        with torch.no_grad():
            self.p_alpha1.add_(SIG_ALPHA * torch.randn(nch, generator=g)); self.p_alpha2.add_(SIG_ALPHA * torch.randn(nch, generator=g))
            self.p_vth.add_(SIG_VTH * torch.randn(nch, generator=g)); self.p_vth_d.add_(SIG_VTH * torch.randn(nch, generator=g))
        self.nch = nch

    def forward(self, c):
        shp = (1, 1, self.nch)
        a1, a2, b1, b2, g1, g2, vts, k, vtd = (p.view(shp) for p in self.params())
        vd = vs = sd = ss = torch.zeros_like(c[..., 0]); SD, SS, SM = [], [], []
        for t in range(c.shape[-1]):
            ct = c[..., t]
            vd = a1 * vd + b1 * vs + (1 - a1) * ct - g1 * vtd * sd; sd = T2.Escalon.apply(vd - vtd)
            vs = a2 * vs + b2 * vd + (1 - a2) * ct - g2 * vts * ss; ss = T2.Escalon.apply(vs - vts)
            SD.append(sd); SS.append(ss); SM.append(k * sd + (1 - k) * ss)
        return torch.stack(SD, -1), torch.stack(SS, -1), torch.stack(SM, -1)


def hacer_red(brazo, T=32, C=10, semilla=0):
    if brazo != 'Sh':
        return BZ.hacer_red(brazo, T, C)
    red = BZ.hacer_red('S', T, C); dm, dff = T2.DM, T2.DFF
    red.ts_embed = TSLIFHet(dm, vth=-2.0, semilla=semilla + 1)
    red.ts_ff1 = TSLIFHet(dff, a1=0.5, a2=0.5, vth=-2.0, semilla=semilla + 2)
    red.ts_ff2 = TSLIFHet(dm, a1=0.5, a2=0.5, vth=-2.0, semilla=semilla + 3)
    red.ts_res = TSLIFHet(dm, a1=0.5, a2=0.5, vth=-2.0, semilla=semilla + 4)
    return red


parametros = BZ.parametros

if __name__ == '__main__':
    n = {b: parametros(hacer_red(b)) for b in ('S', 'Sh', 'A')}
    print('parametros entrenables:', n, '| Sh - S =', n['Sh'] - n['S'], '(+%.1f %%)' % (100 * (n['Sh'] / n['S'] - 1)))
    r = hacer_red('Sh'); x = torch.randn(4, 32, 10); lo = r(x); print('logit', lo.shape, float(lo.mean()))
    lo.sum().backward(); print('gradiente por canal en ts_embed.p_alpha1 no nulo:', bool((r.ts_embed.p_alpha1.grad.abs() > 0).any()), '| alpha1 inicial (min, max):', [round(float(v), 3) for v in (torch.sigmoid(r.ts_embed.p_alpha1).min(), torch.sigmoid(r.ts_embed.p_alpha1).max())])
    r0 = BZ.hacer_red('S'); r0.load_state_dict({k: v for k, v in r0.state_dict().items()}); print('S sigue intacta:', parametros(r0) == n['S'])
