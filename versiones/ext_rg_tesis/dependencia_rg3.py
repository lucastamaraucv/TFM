"""Copia de ext_micro/dependencia_rg.py para una semilla cualquiera de desarrollo: dependencia_rg3.py <pesos.pt> <salida.json>. De que depende RG ya entrenada (60 epocas). Solo dias de desarrollo. Se cambia una pieza sin reentrenar: mide dependencia, no ventaja (la ventaja la mide la gemela entrenada)."""
import sys, json; sys.path[:0] = ['C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
import numpy as np, torch, math, torch.nn.functional as F, entrenar_micro as T, red_micro as RM, tia1s_modelo as TM, recurrente as RE
torch.set_num_threads(2); D = T.Datos(); r = RM.CATALOGO['RG'](D.q9); D.ne1 = 21; r.load_state_dict(torch.load(sys.argv[1])); r.eval(); f = D.fm; y = D.Y[f].astype(float); MODO = {'A': None, 'a': None}; ACU = []


def fw(self, x, q):
    B, Tm, _ = x.shape; h = lambda v: .02 + .48*torch.sigmoid(v); g = self.wg(x); Ug = self.Ug
    if MODO['a'] == 'fija': g = g*0; Ug = Ug*0
    Dd, V, sd, ss, a = RE.rtslif(self.wi(x), g, self.U, Ug, self.l0, h(self.rho_d), h(self.rho_s)); val = self.wv(torch.cat([Dd, V], -1)); b = F.pad(self.rpb, (1, 0)).flip(-1); self.tasa = ss.mean((0, 1))
    k = self.wk(torch.cat([sd, ss], -1)).view(B, Tm, self.cab, self.dk); L = torch.einsum('bhd,bthd->bht', self.wq(q).view(B, self.cab, self.dk), k)/math.sqrt(self.dk); A = torch.softmax(L + b[None], -1)
    if MODO['A'] == 'uniforme': A = torch.full_like(A, 1/Tm)
    if MODO['A'] == 'solo posicion': A = torch.softmax(b, -1)[None].expand_as(A)
    if MODO['A'] == 'otro ejemplo': A = A.roll(1, 0)
    if MODO['A'] is None and MODO['a'] is None: j = torch.arange(Tm - 1, -1, -1.); ACU.append((self.n, float((A*j).sum(-1).mean()), float(torch.exp((A*(A + 1e-9).log()).sum(-1)).mean()), float(A[..., -1].mean()), float(a.std(1).mean()), float(self.tasa.mean())))
    v = torch.einsum('bht,bthc->bhc', A, val.view(B, Tm, self.cab, -1)).flatten(1); return v, A, torch.cat([Dd[:, -1], V[:, -1]], -1)


RM.CapaRG.forward = fw; R = {}
for n, m in (('entera', {}), ('pesos uniformes', {'A': 'uniforme'}), ('solo sesgo temporal, sin contenido', {'A': 'solo posicion'}), ('atencion de otro ejemplo', {'A': 'otro ejemplo'}), ('fuga sin contexto', {'a': 'fija'})):
    MODO.update({'A': None, 'a': None} | m); z = T.predecir(r, D, f, ('z', 'z0')); R[n] = [float(TM.auc(y, z['z'])), float(TM.auc(y, z['z0']))]; print(n, [round(v, 5) for v in R[n]], flush=True)
s = np.array(ACU[0::2]), np.array(ACU[1::2])
for c, v in (('1 s', s[0]), ('100 ms', s[1])): R['memoria ' + c] = dict(zip(('retardo medio (pasos)', 'inverso de los pasos efectivos', 'peso del ultimo paso', 'variacion de la fuga en la ventana', 'tasa de disparo'), v[:, 1:].mean(0).round(4).tolist())); print(c, R['memoria ' + c])
json.dump(R, open(sys.argv[2], 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
