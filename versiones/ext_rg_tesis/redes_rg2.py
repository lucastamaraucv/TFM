"""LSTM con los mismos datos que RG y GRU2eg (21 canales por segundo y 14 cada 100 ms). Tamano parecido al de GRU2eg."""
import sys; sys.path[:0] = ['C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
import redes_rg, red_micro as RM, torch.nn as nn


class LSTM2e(RM.GRU2):
    ne1 = 21
    def __init__(self, q9, h=(52, 70)): super().__init__(q9, h, tipo='LSTM'); self.g1 = nn.LSTM(21, h[0], batch_first=True)


RM.CATALOGO |= {'LSTM2eg': lambda q: LSTM2e(q)}
