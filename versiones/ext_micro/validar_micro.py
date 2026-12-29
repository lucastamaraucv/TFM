"""Comprueba la rejilla de 100 ms contra el panel de 1 s del trabajo (bid, ask, obi, edad y tfi no; medio, spread, obi y ultimo estado si) y contra una suma directa de aggTrades."""
import sys, os, numpy as np, pandas as pd
import construir_micro as M
for d in sys.argv[1:]:
    A = np.load(f'{M.SAL}/{d}.npy'); f = [x for x in (f'C:/datos_tslif/seg_fase0/{d}.npz', f'C:/datos_tslif/seg_impares/{d}.npz') if os.path.exists(x)][0]; z = np.load(f)
    s = A[::10]; ok = np.isfinite(z['mid']) & np.isfinite(s[:, 0]); mid = s[:, 0] * M.TICK / 2; obi = (s[:, 1] - s[:, 2]) / (s[:, 1] + s[:, 2])
    print(d, 'segundos', ok.sum(), '| medio igual', np.mean(np.abs(mid - z['mid'])[ok] < .01).round(6), '| obi igual', np.mean(np.abs(obi - z['X'][:, 4])[ok] < 1e-4).round(6), '| spr igual', np.mean(np.abs(s[:, 3] - z['X'][:, 8])[ok] < 1e-3).round(6), '| columnas X', z['X'].shape)
    r = np.flatnonzero(ok & ~(np.abs(mid - z['mid']) < .01)); print('   distintos en', r[:6], mid[r[:4]], z['mid'][r[:4]])
    t = pd.read_csv(f'{M.RAW}/aggTrades/BTCUSDT/BTCUSDT-aggTrades-{d}.zip', compression='zip'); k = ((t.transact_time.to_numpy() - int(np.datetime64(d).astype('datetime64[ms]').astype(np.int64))) // 100) + 1
    v = np.bincount(k, weights=np.where(t.is_buyer_maker, 0, t.quantity), minlength=M.NK + 1); w = np.bincount(k, weights=np.where(t.is_buyer_maker, t.quantity, 0), minlength=M.NK + 1); print('   trades: max dif compra/venta', np.abs(v - A[:, 9]).max(), np.abs(w - A[:, 10]).max(), 'n', int(A[:, 11:13].sum()), len(t))
    print('   medias', {c: round(float(np.nanmean(A[:, i])), 3) for i, c in enumerate(M.CANALES)})
