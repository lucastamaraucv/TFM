"""Red TS-LIF OFICIAL (Feng et al., ICLR 2025; codigo oficial = TS-TCN, SeqSNN/network/snn/spike_tcn.py) adaptada a clasificar la direccion.

Se usan TAL CUAL los archivos oficiales TSLIF.py (neurona TSLIFNode), TSLIF_base.py y surrogate.py (copia en seqsnn_oficial/, con el diff en DIFF_TSLIF_vs_oficial.txt).
El bloque temporal y el codificador convolucional reproducen spike_tcn.py y encoding/snntorch/encoder.py (mismas capas, mismos hiperparametros del YAML
oficial pems-bay: kernel 3, 3 niveles, 16 canales, dilatacion 2, 4 micro-pasos, oculto 64).

DESVIACIONES DOCUMENTADAS (todas necesarias para clasificar ventanas independientes):
 1. Cabeza: Linear(C->1) sobre los C canales de salida en CADA posicion (el oficial pronostica con la ultima posicion); la perdida supervisa todas las
    posiciones con la misma mascara que la red con atencion (mismo regimen).
 2. Se reinician los estados de TODOS los nodos y del codificador en cada pasada (el runner oficial solo reinicia net[0].tslif).
 3. ALPHA_DIM = longitud de la ventana (32) en lugar de 128 (el propio codigo oficial indica 'dimension should change to fit the dataset').
 4. Cada nodo recibe su propio tensor de decaimientos (el valor por defecto del oficial es un tensor compartido entre nodos).
 5. Sin codificacion posicional por neurona (pe_type none): no forma parte del nucleo TS-LIF.
"""
import sys
sys.path.insert(0, 'C:/tscmp/src/seqsnn_oficial')
sys.path.insert(0, '<CARPETA_DEL_AUTOR>/TS-LIF/libreria_snntorch_vendorizada')
import torch
from torch import nn
from torch.nn.utils import weight_norm
import snntorch as snn
from snntorch import surrogate as snn_surrogate
from snntorch import utils as snn_utils
import TSLIF as OF                      # archivo oficial (importacion ajustada)
from surrogate import atan as SG        # archivo oficial


class Chomp2d(nn.Module):               # identico a SeqSNN/module/basic_transform.py
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :, : -self.chomp_size].contiguous()


class ConvEncoder(nn.Module):           # identico a SeqSNN/module/encoding/snntorch/encoder.py
    def __init__(self, output_size, kernel_size=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=output_size, kernel_size=(1, kernel_size), stride=1, padding=(0, kernel_size // 2)),
            nn.BatchNorm2d(output_size))
        self.lif = snn.Leaky(beta=0.99, spike_grad=snn_surrogate.atan(alpha=2.0), init_hidden=True, output=False)

    def forward(self, inputs):          # inputs: batch, L, C
        inputs = inputs.permute(0, 2, 1).unsqueeze(1)
        return self.lif(self.encoder(inputs))


class NodoTSLIF(OF.TSLIFNode):
    """TSLIFNode oficial; opcionalmente registra la tasa de espigas del soma y de la dendrita (diagnostico, no cambia la dinamica)."""
    medir = False

    def __init__(self, **kw):
        super().__init__(decay_factor=torch.tensor([0.8, 0.2, 0.3, 0.7], dtype=torch.float), **kw)   # desviacion 4
        self.tasas = []

    def sl_neuronal_fire(self):
        s_s, s_l = super().sl_neuronal_fire()
        if NodoTSLIF.medir:
            self.tasas.append((float(s_s.detach().mean()), float(s_l.detach().mean())))
        return s_s, s_l


class BloqueTemporal2D(nn.Module):      # identico a SpikeTemporalBlock2D de spike_tcn.py (sin impresiones)
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, num_steps=4):
        super().__init__()
        self.num_steps = num_steps
        self.conv1 = weight_norm(nn.Conv2d(n_inputs, n_outputs, (1, kernel_size), stride=stride, padding=(0, padding), dilation=(1, dilation)))
        self.bn1 = nn.BatchNorm2d(n_outputs)
        self.chomp1 = Chomp2d(padding)
        self.tslif1 = NodoTSLIF(surrogate_function=SG.apply)
        self.conv2 = weight_norm(nn.Conv2d(n_outputs, n_outputs, (1, kernel_size), stride=stride, padding=(0, padding), dilation=(1, dilation)))
        self.bn2 = nn.BatchNorm2d(n_outputs)
        self.chomp2 = Chomp2d(padding)
        self.tslif2 = NodoTSLIF(surrogate_function=SG.apply)
        self.downsample = nn.Conv2d(n_inputs, n_outputs, (1, 1)) if n_inputs != n_outputs else None
        self.tslif = NodoTSLIF(surrogate_function=SG.apply)
        self.conv1.weight.data.normal_(0, 0.01)       # init_weights del oficial (esta definida pero no se llama en el original; se aplica la misma N(0,0.01))
        self.conv2.weight.data.normal_(0, 0.01)

    def _repetir(self, nodo, x):
        s = [nodo(x) for _ in range(self.num_steps)]
        return torch.stack(s, dim=-1).mean(-1)

    def forward(self, x):
        out1 = self.chomp1(self.bn1(self.conv1(x)))
        spks1 = self._repetir(self.tslif1, out1)
        out2 = self.chomp2(self.bn2(self.conv2(spks1)))
        spks2 = self._repetir(self.tslif2, out2)
        res = x if self.downsample is None else self.downsample(x)
        return self._repetir(self.tslif, spks2 + res)


class RedTSLIFOficial(nn.Module):
    def __init__(self, C=10, T=32, hidden=64, channel=16, levels=3, dilation=2, kernel=3, num_steps=4):
        super().__init__()
        OF.ALPHA_DIM = T                               # desviacion 3: antes de crear los nodos
        self.C, self.T = C, T
        self.encoder = ConvEncoder(hidden)
        chs = [channel] * levels + [1]
        capas = []
        for i in range(levels + 1):
            d = dilation ** i
            capas.append(BloqueTemporal2D(hidden if i == 0 else chs[i - 1], chs[i], kernel, 1, d, (kernel - 1) * d, num_steps))
        self.network = nn.Sequential(*capas)
        self.head = nn.Linear(C, 1)

    def reiniciar(self):                               # desviacion 2
        snn_utils.reset(self.encoder)
        for m in self.modules():
            if isinstance(m, OF.TSLIFNode):
                m.reset()

    def todo(self, x):
        """x: [B, T, C] -> (logit [B,T], ...) con la misma interfaz que RedTIA.todo."""
        self.reiniciar()
        spk = self.network(self.encoder(x)).squeeze(1)        # [B, C, L]
        logit = self.head(spk.permute(0, 2, 1))[..., 0]       # [B, L]
        return logit, logit, None, [], []

    def forward(self, x):
        return self.todo(x)[0][:, -1]

    def tasas_de_espigas(self):
        out = {}
        for n, m in self.named_modules():
            if isinstance(m, NodoTSLIF) and m.tasas:
                s = sum(a for a, _ in m.tasas) / len(m.tasas); l = sum(b for _, b in m.tasas) / len(m.tasas)
                out[n] = {'soma': s, 'dendrita': l}
        return out
