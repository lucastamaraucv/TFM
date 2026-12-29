"""Igual que entrenar_micro.py, pero la mitad de la perdida imita la media de tres redes ya entrenadas en los mismos dias internos (RG 60 ep., GRU2eg 60 ep., RGg 30 ep.). Solo desarrollo. No toca entrenar_micro.py."""
import sys; F = 'C:/tscmp/ext_micro/entrenar_micro.py'; s = open(F, encoding='utf-8').read(); a = "            if 'aux' in o: l = l +"; assert s.count(a) == 1; sys.argv[0] = F
sys.path[:0] = ['C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
import red_micro as RM, numpy as np, torch
PROF = []
def DEST(o, x, xf):
    if not PROF:
        q = np.load('C:/datos_tslif/micro_prep/filas.npz', allow_pickle=True)['q9']
        for n, p in (('RG', 'p8L_RG_s1'), ('GRU2eg', 'p10_GRU2eg_s1'), ('RGg', 'p5_RGg_s1')): r = RM.CATALOGO[n](q); r.load_state_dict(torch.load(f'C:/tscmp/out/ext_micro/{p}.pt')); PROF.append(r.eval())
    with torch.no_grad(): t = torch.sigmoid(sum(r(x, xf) for r in PROF)/3)
    return torch.nn.functional.binary_cross_entropy_with_logits(o['z'], t)
exec(compile(s.replace(a, "            l = .5*l + .5*DEST(o, x, xf)\n" + a), F, 'exec'), {'__name__': '__main__', '__file__': F, 'DEST': DEST})
