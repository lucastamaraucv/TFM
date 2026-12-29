import sys; sys.path[:0] = ['C:/tscmp/ext_rg_tesis']
import redes_rg, red_micro as RM, numpy as np, torch, time; torch.set_num_threads(4); q = np.load('C:/datos_tslif/micro_prep/filas.npz', allow_pickle=True)['q9']; x, xf, y = torch.randn(512, 32, 21), torch.randn(512, 32, 14), (torch.rand(512) > .5).float()
for n in ('RG', 'RG-R', 'RG-B', 'RG-S', 'RG-Sp'):
    torch.manual_seed(1); r = RM.CATALOGO[n](q); r.calibrar2(x, xf)
    for i in range(4):
        if i == 1: t = time.time()
        r.zero_grad(); o = r(x, xf, audit=True); RM.perdida(o, y, 1., 1.).backward()
    mal = [k for k, p in r.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum() == 0]; print(n, sum(p.numel() for p in r.parameters()), 'parametros', round((time.time() - t)/3*1000), 'ms; sin gradiente', mal)
    with torch.no_grad(): r.eval(); a = r(x, xf); x2, f2 = x.clone(), xf.clone(); x2[:, :-1] = 0; f2[:, :-1] = 0; print('   cambia al borrar el pasado:', float((r(x2, f2) - a).abs().mean()))
