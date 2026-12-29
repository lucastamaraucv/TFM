import sys, json, numpy as np
sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import tia1s_modelo as TM
esc = json.load(open('C:/datos_tslif/tia1s/modelo_1/escalado.json', encoding='utf-8'))
dias_fn, cargar_fn = TM.fuente_datos('npz'); sel = TM.elegir_dias(dias_fn(), 146); D = cargar_fn(sel)
X = np.ascontiguousarray(D['X'], np.float32); S = TM.preparar_datos(D, 32)
tr_d, va_d, te_d, _ = TM.dividir_dias(len(S['nombres']), S['t_dia'])
f_tr = np.flatnonzero(S['ok'] & S['lab'] & np.isin(S['dcod'], tr_d))
mu, sd = TM.ajustar_escalado(X, f_tr, np.random.default_rng(20261022))
print(f"{'rasgo':<9}{'mu_aqui':>12}{'mu_modelo1':>12}{'dif_mu':>10}{'sd_aqui':>10}{'sd_modelo1':>11}{'dif_sd':>10}")
for i, r in enumerate(TM.RASGOS):
    print(f"{r:<9}{mu[i]:12.5f}{esc['mu'][i]:12.5f}{mu[i]-esc['mu'][i]:10.5f}{sd[i]:10.5f}{esc['sd'][i]:11.5f}{sd[i]-esc['sd'][i]:10.5f}")
