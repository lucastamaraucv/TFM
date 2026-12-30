"""Prueba objetiva de fuga (causalidad) para TIA-LIF.
Si se cambian los dias FUTUROS de la ventana (posiciones > t0), las predicciones de las posiciones <= t0
NO deben cambiar. Tambien verifica que la version sin fuga da la MISMA prediccion en la ultima posicion
que la original con los mismos pesos (la correccion no cambia la prediccion real de mañana)."""
import importlib, sys
import numpy as np
import torch
import pandas as pd

T, C = 32, 5
torch.manual_seed(0)
mods = {n: importlib.import_module(n) for n in ('tia_lif_original_ref', 'tia_lif_sinfuga')}

def build(mod):
    torch.manual_seed(1)
    m = mod.TIALIFRegressor(input_channels=C, out_channels=2, d_model=32, d_ff=64, n_heads=4, seq_len=T)
    return m.eval()

x = torch.randn(4, T, C)
res = {}
for name, mod in mods.items():
    m = build(mod)
    with torch.no_grad():
        y0 = m(x)['y_hat']
        worst = 0.0
        for t0 in (5, 15, 25, T - 2):
            x2 = x.clone(); x2[:, t0 + 1:, :] = torch.randn_like(x2[:, t0 + 1:, :]) * 3
            y2 = m(x2)['y_hat']
            worst = max(worst, (y2[:, :t0 + 1] - y0[:, :t0 + 1]).abs().max().item())
    res[name] = (m, y0)
    print(f"{name}: max cambio en posiciones pasadas al alterar el futuro = {worst:.3e} -> "
          f"{'FUGA' if worst > 1e-5 else 'SIN FUGA (causal)'}")

m_orig, y_orig = res['tia_lif_original_ref']
m_fix = build(mods['tia_lif_sinfuga']); m_fix.load_state_dict(m_orig.state_dict())
with torch.no_grad():
    y_fix = m_fix(x)['y_hat']
print(f"ultima posicion, original vs sin-fuga (mismos pesos): max dif = {(y_fix[:, -1] - y_orig[:, -1]).abs().max().item():.3e}")

# normalizacion: las features de entrenamiento no dependen de los datos de validacion
df = pd.read_csv('btc_usd_daily_history.csv')
fit = int((len(df) - 128) * 0.85) + 128
f1 = mods['tia_lif_sinfuga']._build_features(df, fit_rows=fit)
df2 = df.copy(); df2.loc[fit + 5:, 'close'] = df2.loc[fit + 5:, 'close'] * 3.0
f2 = mods['tia_lif_sinfuga']._build_features(df2, fit_rows=fit)
print(f"normalizacion: cambiar precios de validacion altera features de entrenamiento en {np.abs(f1[:fit] - f2[:fit]).max():.3e} "
      f"-> {'OK' if np.abs(f1[:fit] - f2[:fit]).max() < 1e-6 else 'FUGA'}")
f3 = mods['tia_lif_original_ref']._build_features(df); f4 = mods['tia_lif_original_ref']._build_features(df2)
print(f"normalizacion original: misma prueba -> {np.abs(f3[:fit] - f4[:fit]).max():.3e}")

# z-score movil (TL-2): alterar precios despues de la fila k no cambia ninguna feature de filas <= k
m = mods['tia_lif_sinfuga']
for W in (64, 128):
    k = 3000
    g1 = m._build_features(df, roll_win=W)
    df3 = df.copy(); df3.loc[k + 1:, 'close'] = df3.loc[k + 1:, 'close'] * 2.5
    g2 = m._build_features(df3, roll_win=W)
    d = np.abs(g1[:k + 1] - g2[:k + 1]).max()
    print(f"z-score movil W={W}: cambio en filas pasadas al alterar el futuro = {d:.3e} -> {'OK causal' if d < 1e-6 else 'FUGA'}")

# Prueba t+2 (--shift-future --horizon 2): la posicion p puede ver el dia p+1 ("hoy"), NUNCA p+2 o despues.
m.SHIFT_FUTURE = True
ms = build(m)
with torch.no_grad():
    y0 = ms(x)['y_hat']; peor_lejano = 0.0; usa_p1 = 0.0
    for t0 in (5, 15, 25):
        x2 = x.clone(); x2[:, t0 + 2:, :] = torch.randn_like(x2[:, t0 + 2:, :]) * 3     # altera p+2 en adelante
        peor_lejano = max(peor_lejano, (ms(x2)['y_hat'][:, :t0 + 1] - y0[:, :t0 + 1]).abs().max().item())
        x3 = x.clone(); x3[:, t0 + 1, :] = torch.randn_like(x3[:, t0 + 1, :]) * 3         # altera solo p+1
        usa_p1 = max(usa_p1, (ms(x3)['y_hat'][:, t0] - y0[:, t0]).abs().max().item())
m.SHIFT_FUTURE = False
print(f"shift t+1: cambio en p al alterar dias >= p+2 = {peor_lejano:.3e} -> {'OK (no ve mas alla de p+1)' if peor_lejano < 1e-5 else 'FUGA'}"
      f" | cambio al alterar p+1 = {usa_p1:.3e} -> {'ve p+1 (esperado)' if usa_p1 > 1e-5 else 'no ve p+1'}")
# etiquetas horizonte 2: y[p] = sube(dia p+2)
xh, yh = m.build_dataset_fast(df, 32, False, task='classification', train_ratio=0.70, label='zero', horizon=2)
r = df['close'].astype(float).pct_change().fillna(0.0).to_numpy()
idx, p = 10, 7; i = idx + 32
print(f"horizonte 2: etiqueta y[{idx},{p}]={int(yh[idx, p, 0])} vs sube(dia {i - 32 + p + 2})={int(r[i - 32 + p + 2] > 0)} "
      f"-> {'OK' if int(yh[idx, p, 0]) == int(r[i - 32 + p + 2] > 0) else 'ERROR'}")
