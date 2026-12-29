"""Comparadores neuronales del TFM: LSTM y DeepLOB adaptado. Ambos reciben ventanas [B, T=32, C=10] y devuelven UN logit por ventana (lectura del ultimo paso).
 - LSTM: torch.nn.LSTM unidireccional de una capa (hidden 48) + Linear(48, 1).
 - DeepLOB adaptado: capas y orden del cuaderno oficial de Zhang et al. (zcakhaa, jupyter_pytorch/run_train_pytorch.ipynb, SHA-256 17ec6a66...), con CAMBIOS MINIMOS declarados:
     entrada 10 rasgos en lugar de 40 columnas (precio-volumen por nivel): conv1 (1,2) paso 2: 10->5; conv2 (1,2) paso 2: 5->2; conv3 (1,2): 2->1 (en el oficial (1,10));
     tiempo: 32 -> 14 tras las seis convoluciones (4,1) validas; inception y LSTM(192,64) iguales; salida 1 logit (BCE binaria) en lugar de softmax de 3 clases.
"""
import torch
import torch.nn as nn


class LSTMUltimoPaso(nn.Module):
    def __init__(self, n_rasgos=10, oculto=48):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_rasgos, hidden_size=oculto, num_layers=1, batch_first=True)
        self.salida = nn.Linear(oculto, 1)

    def forward(self, x):                         # x: [B, T, C]
        h, _ = self.lstm(x)
        return self.salida(h[:, -1, :]).squeeze(-1)


def _bloque_conv(entrada, ancho_kernel, paso, act):
    return nn.Sequential(
        nn.Conv2d(entrada, 32, kernel_size=(1, ancho_kernel), stride=(1, paso)), act(), nn.BatchNorm2d(32),
        nn.Conv2d(32, 32, kernel_size=(4, 1)), act(), nn.BatchNorm2d(32),
        nn.Conv2d(32, 32, kernel_size=(4, 1)), act(), nn.BatchNorm2d(32))


class DeepLOBAdaptado(nn.Module):
    def __init__(self):
        super().__init__()
        lk = lambda: nn.LeakyReLU(negative_slope=0.01)
        self.conv1 = _bloque_conv(1, 2, 2, lk)                       # 10 -> 5
        self.conv2 = _bloque_conv(32, 2, 2, nn.Tanh)                 # 5 -> 2
        self.conv3 = _bloque_conv(32, 2, 1, lk)                      # 2 -> 1   (oficial: ancho 10 sobre 10 columnas)
        self.inp1 = nn.Sequential(nn.Conv2d(32, 64, (1, 1), padding='same'), lk(), nn.BatchNorm2d(64),
                                  nn.Conv2d(64, 64, (3, 1), padding='same'), lk(), nn.BatchNorm2d(64))
        self.inp2 = nn.Sequential(nn.Conv2d(32, 64, (1, 1), padding='same'), lk(), nn.BatchNorm2d(64),
                                  nn.Conv2d(64, 64, (5, 1), padding='same'), lk(), nn.BatchNorm2d(64))
        self.inp3 = nn.Sequential(nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0)),
                                  nn.Conv2d(32, 64, (1, 1), padding='same'), lk(), nn.BatchNorm2d(64))
        self.lstm = nn.LSTM(input_size=192, hidden_size=64, num_layers=1, batch_first=True)
        self.salida = nn.Linear(64, 1)

    def forward(self, x):                         # x: [B, T, C] -> [B, 1, T, C]
        x = self.conv3(self.conv2(self.conv1(x.unsqueeze(1))))
        x = torch.cat((self.inp1(x), self.inp2(x), self.inp3(x)), dim=1)
        x = x.permute(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], -1)   # [B, 14, 192]
        h, _ = self.lstm(x)
        return self.salida(h[:, -1, :]).squeeze(-1)


class GRUOficial(nn.Module):
    """Estructura de TSRNN del codigo oficial de TS-LIF (SeqSNN/network/ann/tsrnn.py): Linear + ReLU -> GRU -> ultimo estado, mas una cabeza lineal de 1 logit."""
    def __init__(self, n_rasgos=10, oculto=42):
        super().__init__()
        self.codificador = nn.Sequential(nn.Linear(n_rasgos, oculto), nn.ReLU())
        self.gru = nn.GRU(input_size=oculto, hidden_size=oculto, num_layers=1, batch_first=True)
        self.salida = nn.Linear(oculto, 1)

    def forward(self, x):
        h, _ = self.gru(self.codificador(x))
        return self.salida(h[:, -1, :]).squeeze(-1)


class _BloqueTemporalCausal(nn.Module):
    """TemporalBlock del codigo oficial (tcn2d.py) en version 1D causal: dos convoluciones dilatadas con weight_norm, recorte causal, LeakyReLU y conexion residual."""
    def __init__(self, entrada, salida, kernel, dilatacion):
        super().__init__()
        wn = nn.utils.weight_norm
        self.relleno = (kernel - 1) * dilatacion
        self.conv1 = wn(nn.Conv1d(entrada, salida, kernel, padding=self.relleno, dilation=dilatacion))
        self.conv2 = wn(nn.Conv1d(salida, salida, kernel, padding=self.relleno, dilation=dilatacion))
        self.act = nn.LeakyReLU()
        self.baja = nn.Conv1d(entrada, salida, 1) if entrada != salida else None
        for c in (self.conv1, self.conv2): c.weight_v.data.normal_(0, 0.01)

    def forward(self, x):
        T = x.shape[-1]
        y = self.act(self.conv1(x)[..., :T])                      # recorte causal (Chomp)
        y = self.act(self.conv2(y)[..., :T])
        return self.act(y + (x if self.baja is None else self.baja(x)))


class TCNOficial(nn.Module):
    """TCN con la configuracion del oficial (kernel 3, 3 niveles, dilatacion base 2); los 10 rasgos son los canales de entrada; lectura del ultimo paso."""
    def __init__(self, n_rasgos=10, canales=26, niveles=3, kernel=3, base=2):
        super().__init__()
        self.bloques = nn.Sequential(*[_BloqueTemporalCausal(n_rasgos if i == 0 else canales, canales, kernel, base ** i) for i in range(niveles)])
        self.salida = nn.Linear(canales, 1)

    def forward(self, x):                                         # [B, T, C] -> [B, C, T]
        return self.salida(self.bloques(x.transpose(1, 2))[..., -1]).squeeze(-1)


class _CapaITransformer(nn.Module):
    """EncoderLayer del oficial (itransformer.py): atencion completa sin mascara entre los tokens de variable, FFN de convoluciones 1x1 (= lineales), dos LayerNorm, residuales."""
    def __init__(self, d_modelo, cabezas, d_ff, dropout):
        super().__init__()
        self.cabezas = cabezas
        self.q, self.k, self.v, self.o = (nn.Linear(d_modelo, d_modelo) for _ in range(4))
        self.ff1, self.ff2 = nn.Linear(d_modelo, d_ff), nn.Linear(d_ff, d_modelo)
        self.n1, self.n2 = nn.LayerNorm(d_modelo), nn.LayerNorm(d_modelo)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                                         # x: [B, N, E]
        B, N, E = x.shape; H = self.cabezas
        q, k, v = (f(x).view(B, N, H, E // H).transpose(1, 2) for f in (self.q, self.k, self.v))
        a = self.drop(torch.softmax(q @ k.transpose(-1, -2) / (E // H) ** 0.5, dim=-1))
        x = self.n1(x + self.drop(self.o((a @ v).transpose(1, 2).reshape(B, N, E))))
        return self.n2(x + self.drop(self.ff2(self.drop(torch.nn.functional.gelu(self.ff1(x))))))


class ITransformerAdaptado(nn.Module):
    """iTransformer (Liu et al. 2024) segun el codigo oficial de TS-LIF: cada VARIABLE es un token (su serie de T=32 pasos se incrusta con una capa lineal); 2 capas; GELU.
    normalizar=True replica la normalizacion por ventana del oficial (resta la media y divide por la desviacion de cada variable en la ventana); normalizar=False la omite.
    Cabeza propia (el oficial deja la proyeccion al modelo): concatena los 10 tokens y Linear a 1 logit."""
    def __init__(self, n_rasgos=10, T=32, d_modelo=24, cabezas=4, d_ff=52, capas=2, dropout=0.1, normalizar=True):
        super().__init__()
        self.normalizar = normalizar
        self.incrusta = nn.Linear(T, d_modelo)
        self.capas = nn.ModuleList([_CapaITransformer(d_modelo, cabezas, d_ff, dropout) for _ in range(capas)])
        self.norma = nn.LayerNorm(d_modelo)
        self.salida = nn.Linear(n_rasgos * d_modelo, 1)

    def forward(self, x):                                         # x: [B, T, C]
        if self.normalizar:
            x = x - x.mean(1, keepdim=True)
            x = x / torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5)
        z = self.incrusta(x.transpose(1, 2))                      # [B, C, E]
        for c in self.capas: z = c(z)
        return self.salida(self.norma(z).flatten(1)).squeeze(-1)


def hacer_comparador(nombre):
    return {'LSTM': LSTMUltimoPaso, 'DeepLOB': DeepLOBAdaptado, 'GRU': GRUOficial, 'TCN': TCNOficial,
            'iTransformer': lambda: ITransformerAdaptado(normalizar=True),
            'iTransformer_sinNorm': lambda: ITransformerAdaptado(normalizar=False)}[nombre]()


def parametros(red):
    return sum(p.numel() for p in red.parameters() if p.requires_grad)


if __name__ == '__main__':
    torch.manual_seed(0)
    for n in ('LSTM', 'DeepLOB'):
        r = hacer_comparador(n); r.eval(); x = torch.randn(4, 32, 10)
        print(n, 'parametros:', parametros(r), '| salida', tuple(r(x).shape))
    d = DeepLOBAdaptado().eval(); x = torch.randn(2, 1, 32, 10)
    a = d.conv1(x); b = d.conv2(a); c = d.conv3(b); print('formas DeepLOB conv1/conv2/conv3:', tuple(a.shape), tuple(b.shape), tuple(c.shape))
    # causalidad: cambiar el futuro (despues de la ventana) no cambia nada porque la ventana termina en t; cambiar el ultimo paso SI cambia el logit
    for n in ('LSTM', 'DeepLOB'):
        r = hacer_comparador(n).eval(); x = torch.randn(3, 32, 10); y = x.clone(); y[:, -1, :] += 1.0
        print(n, 'cambia al tocar el ultimo paso:', bool((r(x) - r(y)).abs().max() > 1e-6), '| A=11382 -> relacion', round(parametros(r) / 11382, 3))
