"""Bateria SINTETICA de las variantes de atencion (tialif_variantes.py): ¿funciona el nuevo modelo matematico ANTES de tocar datos reales?
Plan y criterios fijados antes de ejecutar: plans/PLAN_VARIANTES_ATENCION_TIALIF.md. Brazos: M0..M4, TIA sin atencion y un bloque Transformer softmax estandar.
Tareas (T = 32, presupuesto identico: 800 pasos, lote 32, Adam lr 2e-3, recorte 0,5, 1 semilla de inicio comun a todas las variantes):
  P6 recuperacion posicional (y_t = signo de x_{t-16}), P7 memoria asociativa por contenido (de tialif_2h_pruebas_atencion.py, sin cambios);
  P8 SENAL DEBIL tipo mercado: UNA serie larga de 20 000 pasos (ventanas solapadas, como las velas reales), y_t = 1[0,20 c1_t + 0,15 c0_{t-16} + e_t > 0],
     e ~ N(0, 1): AUC bayesiana ≈ 0,609, solo la vela actual ≈ 0,587 -> la informacion del pasado vale ≈ +0,022 de AUC. Prueba en otra serie de 10 000 pasos.
Codex r176: bootstrap de bloques cronologicos (32; sensibilidad 128); no inferioridad frente a M0 por el limite inferior unilateral del 95 %; el veredicto es un
CRIBADO EXPLORATORIO (1 semilla): la variante que pase se repite con varias semillas y una prueba preregistrada independiente antes de datos reales.
Uso: python tialif_variantes_sinteticas.py <salida> [pasos=800]"""
import json, os, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import tialif_2h as T2
import tialif_variantes as TV
import tialif_2h_pruebas_atencion as PA
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

SEM, BATCH, LR, CLIP, TT, LAG = 20261210, 32, 2e-3, 0.5, 32, 16
A_CUR, B_LAG, N_TR, N_TE, NREP = 0.20, 0.15, 20000, 10000, 2000
BRAZOS = ('M0', 'M1', 'M2', 'M3', 'M4', 'sin_atencion', 'control_softmax')


def serie_debil(n, semilla):
    g = np.random.default_rng(semilla); c = g.normal(0, 1, (n, 4)).astype(np.float32)
    z = np.full(n, np.nan); z[LAG:] = A_CUR * c[LAG:, 1] + B_LAG * c[:-LAG, 0] + g.normal(0, 1, n - LAG)
    y = np.where(np.isfinite(z), (z > 0).astype(np.float32), np.nan).astype(np.float32)
    bayes = np.full(n, np.nan); bayes[LAG:] = A_CUR * c[LAG:, 1] + B_LAG * c[:-LAG, 0]
    return c, y, bayes


class GenSerie:
    """Ventanas solapadas de una serie fija (pool finito de ≈ 20 000 etiquetas, como los datos reales); etiquetas solo en p >= LAG (fuente dentro de la ventana)."""
    def __init__(self, c, y): self.c, self.y = c, y; self.ok = np.arange(TT - 1 + LAG, len(y))
    def __call__(self, rng, B):
        t = rng.choice(self.ok, B); idx = t[:, None] + np.arange(-TT + 1, 1)[None, :]
        x = torch.from_numpy(self.c[idx]); y = self.y[idx].copy(); y[:, :LAG] = np.nan
        return x, torch.from_numpy(y), np.full(B, TT - 1 - LAG)


class TIAVar(PA.TIA):
    def __init__(self, C, nombre):
        nn.Module.__init__(self); self.red = TV.red_variante(nombre, C, T=TT); self.con_att = True
    def tras_paso(self):
        T2.proyectar_schur(self.red); self.red.attn.proyectar()
    def pesos_ultima(self, x):
        self.red.attn.guardar = True; self.red.todo(x); self.red.attn.guardar = False; return self.red.attn.a_guardada[:, :, -1, :]


def hacer(nombre, C):
    if nombre == 'sin_atencion': return PA.TIA(C, False)
    if nombre == 'control_softmax': return PA.Softmax(C)
    return TIAVar(C, nombre)


def auc(y, s):
    """AUC de Mann-Whitney por rangos (empates a 0,5; igual a roc_auc_score, comprobado en control_auc); rapido para el bootstrap."""
    from scipy.stats import rankdata
    y = np.asarray(y) > 0.5; r = rankdata(s); n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def control_auc():
    from sklearn.metrics import roc_auc_score
    g = np.random.default_rng(0); y = g.random(5000) < 0.5; s = np.round(g.normal(size=5000) + 0.3 * y, 2); i = g.integers(0, 5000, 5000)
    return abs(auc(y, s) - roc_auc_score(y, s)), abs(auc(y[i], s[i]) - roc_auc_score(y[i], s[i]))


def entrenar(etq, nombre, C, gen, pasos, semilla):
    torch.manual_seed(semilla); net = hacer(nombre, C); opt = torch.optim.Adam(net.parameters(), lr=LR); rng = np.random.default_rng(semilla); t0 = time.process_time(); hist = []
    net.train()
    for paso in range(pasos):
        x, y, _ = gen(rng, BATCH); lg = net.logits(x); m = ~torch.isnan(y); loss = F.binary_cross_entropy_with_logits(lg[m], y[m])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP); opt.step(); net.tras_paso()
        if paso % 200 == 0 or paso == pasos - 1:
            hist.append((paso, round(float(loss), 4))); print(f'{etq} paso {paso} loss {float(loss):.4f} cpu {time.process_time() - t0:.0f}s', flush=True)
    net.eval(); return net, hist, round(time.process_time() - t0, 1)


def logits_lotes(net, x, B=250):
    with torch.no_grad(): return torch.cat([net.logits(x[j:j + B]) for j in range(0, len(x), B)])


def concentracion(net, x, obj, B=250):
    if not isinstance(net, TIAVar): return {}
    with torch.no_grad(): A = torch.cat([net.pesos_ultima(x[j:j + B]) for j in range(0, len(x), B)])
    w = A[torch.arange(len(x)), :, torch.from_numpy(obj)]; hb = int(w.mean(0).argmax())
    at = net.red.attn
    return {'peso_en_objetivo_por_cabeza': [round(float(v), 4) for v in w.mean(0)], 'argmax_en_objetivo_mejor_cabeza': float((A[:, hb].argmax(-1) == torch.from_numpy(obj)).float().mean()),
            'peso_max_medio_ultima_fila': float(A.max(-1).values.mean()), 'delta_d_final': [round(float(v), 5) for v in at.delta_d], 'alpha1_att_final': [round(float(torch.sigmoid(v)), 4) for v in at.p_alpha1_att],
            'tau_final': [round(float(F.softplus(v) + 0.05), 4) for v in at.p_tau]}


def p6_p7(clave, gen, C, pasos, j, res, f):
    for k, nom in enumerate(BRAZOS):
        if nom in res.get(clave, {}): continue
        net, hist, cpu = entrenar(f'{clave}:{nom}', nom, C, gen, pasos, SEM + 10 * j)
        x, y, obj = gen(np.random.default_rng(SEM + 777 + j), 2000); lg = logits_lotes(net, x)
        r = {'acierto_ultima': float(((lg[:, -1] > 0).float() == y[:, -1]).float().mean()), 'historial': hist, 'cpu_s': cpu, **concentracion(net, x, obj)}
        res.setdefault(clave, {})[nom] = r; json.dump(res, open(f, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)


def p8(pasos, res, f):
    c_tr, y_tr, _ = serie_debil(N_TR, SEM + 1); c_te, y_te, bay = serie_debil(N_TE, SEM + 2); gen = GenSerie(c_tr, y_tr)
    te = np.arange(TT - 1 + LAG, N_TE); idx = te[:, None] + np.arange(-TT + 1, 1)[None, :]; xte = torch.from_numpy(c_te[idx]); yte = y_te[te]
    from sklearn.linear_model import LogisticRegression
    trf = np.arange(LAG, N_TR); lr_cur = LogisticRegression(C=1.0, max_iter=2000).fit(c_tr[trf], y_tr[trf])
    ref = {'AUC_bayes': auc(yte, bay[te]), 'AUC_solo_actual_verdadero': auc(yte, c_te[te, 1]), 'AUC_logistica_vela_actual': auc(yte, lr_cur.decision_function(c_te[te]))}
    res.setdefault('P8_senal_debil', {})['referencias'] = ref
    for nom in BRAZOS:
        if nom in res['P8_senal_debil']: continue
        net, hist, cpu = entrenar(f'P8:{nom}', nom, 4, gen, pasos, SEM + 30)
        s = logits_lotes(net, xte)[:, -1].numpy(); np.save(f.replace('.json', f'_P8_{nom}.npy'), s)
        r = {'AUC_ultima': auc(yte, s), 'historial': hist, 'cpu_s': cpu, **concentracion(net, xte[:2000], np.full(2000, TT - 1 - LAG))}
        res['P8_senal_debil'][nom] = r; json.dump(res, open(f, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    # contrastes pareados. Codex r176: las ventanas y puntuaciones se SOLAPAN -> bootstrap circular de bloques cronologicos (32 pasos; sensibilidad 128)
    S = {nom: np.load(f.replace('.json', f'_P8_{nom}.npy')) for nom in BRAZOS}; n = len(yte)
    def bloques(blq, sem):
        ini = np.random.default_rng(sem).integers(0, n, (NREP, int(np.ceil(n / blq)))); return ((ini[:, :, None] + np.arange(blq)) % n).reshape(NREP, -1)[:, :n]
    for blq, clave in ((32, 'contrastes'), (128, 'contrastes_bloque_128')):
        I = bloques(blq, SEM + 99 + blq)
        def par(a, b):
            v = auc(yte, S[a]) - auc(yte, S[b]); bb = np.array([auc(yte[i], S[a][i]) - auc(yte[i], S[b][i]) for i in I])
            return {'dif': v, 'ic95': [float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))], 'lim_inf_unilateral_95': float(np.percentile(bb, 5))}
        res['P8_senal_debil'][clave] = {f'{m}-sin_atencion': par(m, 'sin_atencion') for m in BRAZOS if m != 'sin_atencion'} | {f'{m}-M0': par(m, 'M0') for m in ('M1', 'M2', 'M3', 'M4')}
    json.dump(res, open(f, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)


def veredicto(res):
    p6, p7, p8 = res['P6_posicional'], res['P7_contenido'], res['P8_senal_debil']; ct = p8['contrastes']; v = {}
    for m in ('M0', 'M1', 'M2', 'M3', 'M4'):
        extrae = ct[f'{m}-sin_atencion']['ic95'][0] > 0
        no_peor = m == 'M0' or ct[f'{m}-M0']['lim_inf_unilateral_95'] >= -0.005                   # r176: no inferioridad por el LIMITE inferior, no por la diferencia
        sin_romper = p6[m]['acierto_ultima'] >= p6['M0']['acierto_ultima'] - 0.05 and p7[m]['acierto_ultima'] >= p7['M0']['acierto_ultima'] - 0.05
        v[m] = {'P8_extrae_la_senal_del_pasado': extrae, 'P8_no_peor_que_M0': no_peor, 'P6_P7_sin_romper': sin_romper,
                'PASA_CRIBADO_EXPLORATORIO': extrae and no_peor and sin_romper,                        # r176: solo cribado (1 semilla, IC sin ajustar por 4 variantes)
                'extrae_con_bloque_128': p8['contrastes_bloque_128'][f'{m}-sin_atencion']['ic95'][0] > 0,
                'P8_AUC': p8[m]['AUC_ultima'], 'P8_fraccion_de_la_ganancia_disponible': (p8[m]['AUC_ultima'] - p8['referencias']['AUC_logistica_vela_actual']) / (p8['referencias']['AUC_bayes'] - p8['referencias']['AUC_logistica_vela_actual'])}
    return v


def main(salida, pasos=800):
    import recursos; recursos.limitar(); torch.set_num_threads(1); os.makedirs(salida, exist_ok=True); f = os.path.join(salida, 'VARIANTES_SINTETICAS.json')
    d = control_auc(); print('control AUC rapido vs sklearn (con empates y duplicados):', d, flush=True); assert max(d) < 1e-9
    res = json.load(open(f, encoding='utf-8')) if os.path.exists(f) else {'config': {'SEM': SEM, 'pasos': pasos, 'T': TT, 'LAG': LAG, 'A_CUR': A_CUR, 'B_LAG': B_LAG, 'N_TR': N_TR, 'N_TE': N_TE}}
    p8(pasos, res, f)                                                                              # P8 primero: es la pregunta principal
    p6_p7('P6_posicional', PA.gen_posicional, 4, pasos, 1, res, f); p6_p7('P7_contenido', PA.gen_contenido, 10, pasos, 2, res, f)
    res['VEREDICTO'] = veredicto(res); json.dump(res, open(f, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print('VEREDICTO', json.dumps(res['VEREDICTO']), flush=True); print('FIN_VARIANTES', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 800)
