"""TIA-LIF-MS a 1 SEGUNDO (plans/PLAN_TIALIFMS_1S_VIVO.md, agente A3). Desvío EXPLORATORIO declarado en el plan (Codex r340).

Qué predice: el signo de d1 (cambio del precio MEDIO del libro de futuros BTCUSDT entre el segundo g y g + 1, en semiticks) con la ventana de los
T últimos segundos que TERMINA en g (filas g − T + 1 … g; cada fila usa solo el estado del libro anterior a su segundo). Solo cuentan las filas
con valido1 y d1 ≠ 0 (las de «sin cambio» se informan aparte: frac_sin_cambio).

Red: la MISMA TIA-LIF-MS del proyecto (tiafix_real 'MS' = brazo F2: tiafix_atencion.RedTIAFix con codificador normalizado + AtencionFix(CFG['F2']);
TS-LIF Ts = 6, d_model 32, 4 cabezas, lectura causal de las K = 10 últimas filas), SIN cambios de arquitectura. Cambios DECLARADOS frente a
tiafix_real (1 min):
  (1) entradas = 10 rasgos por segundo RASGOS (los 9 de la Fase 0 + pe60), estandarizados con la media y la desviación de las filas de
      ENTRENAMIENTO, NaN → 0 y recorte a ±CLIP_Z (a 1 s hay colas enormes, p. ej. ask_rel = log(1e-6));
  (2) contexto T segundos (32 por omisión) dentro del mismo día y sin huecos (t_ms contiguos);
  (3) división por DÍAS hacia delante (≈ 70 % antiguos entrenan, ≈ 10 % validan, ≈ 20 % recientes prueban) con embargo de 1 día si dos tramos
      fueran consecutivos (los días de la Fase 0 van de 2 en 2: no hace falta; se anota);
  (4) lote 128 (no 64), hilos torch > 1 y presupuesto de tiempo (la red es lenta en CPU: ≈ 100–250 ventanas/s);
  (5) pérdida = la de BASE (h1min_tia.perdida_mascara: BCE en TODAS las filas etiquetadas de la ventana, peso 2 en la última, clases
      'balanced', pérdidas auxiliares de TIA), AdamW como tiafix_real, parada temprana por la BCE de la última fila en validación.
Rivales en las MISMAS filas de prueba: regresión logística y ExtraTrees sobre un resumen de la ventana (última fila, media, desviación y
última − primera de cada rasgo) y la regla simple del OBI (puntuación = obi). IC 95 % por bootstrap de DÍAS completos y diferencias pareadas.

Uso:
  python tia1s_modelo.py entrenar --entreno-id <id>      (parámetros en btc_cloud.tia1s_entrenos.parametros; progreso en esa fila)
  python tia1s_modelo.py entrenar-local [--dias N] [--epocas E] [--T 32] [--ventanas V] [--fuente pg|npz] [--salida DIR] [--registrar]
  python tia1s_modelo.py humo                             (3 días del panel npz, 1 época mínima, sin PG)
Cancelar un entrenamiento: poner estado = 'cancelar' en su fila de tia1s_entrenos (se comprueba en cada actualización del progreso).
Contraseña de PG solo por la variable de entorno PGPASSWORD."""
import argparse, glob, hashlib, json, math, os, sys, time, traceback
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import recursos                                                                              # antes que numpy (fija hilos de BLAS a 1)
import numpy as np
import torch, torch.nn.functional as F
import tialif_2h as T2
import h1min_tia as HT
import tiafix_atencion as TA

RASGOS = ['r1', 'r5', 'r30', 'vol60', 'obi', 'dmic', 'tfi', 'ask_rel', 'spr', 'pe60']
I_OBI, I_VOL = RASGOS.index('obi'), RASGOS.index('vol60')
CLIP_Z = 10.0
DIR_MODELOS = 'C:/datos_tslif/tia1s'
DIR_LOGS = 'C:/datos_tslif/logs'
DIR_NPZ = 'C:/datos_tslif/seg_fase0'
VARIANTE = 'MS'                                                                              # tiafix_real 'MS' (F2)
DEFECTO = {'dias': 146, 'epocas': 8, 'T': 32, 'ventanas': 24576, 'lote': 128, 'semilla': 20261022, 'n_val': 8192, 'n_prueba_max': 100000,
           'paciencia': 3, 'hilos': 6, 'presupuesto_min': 30.0, 'n_rival_log': 300000, 'n_rival_et': 150000, 'bootstrap': 1000,
           'fuente': 'pg', 'fuente_datos': 'fase0_2023'}
PG = dict(host='127.0.0.1', user='root', dbname='btc_cloud')                                 # contraseña: PGPASSWORD (libpq)


class Cancelado(Exception):
    pass


# ------------------------------------------------------------------------------------------------------------------- utilidades
def conectar(autocommit=True):
    import psycopg2
    c = psycopg2.connect(**PG, connect_timeout=10); c.autocommit = autocommit; return c


def sha_bytes(*arrs):
    h = hashlib.sha256()
    for a in arrs: h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def sha_fichero(f):
    h = hashlib.sha256()
    with open(f, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def limpio(o):
    """Para jsonb: NaN/inf → None, numpy → python."""
    if isinstance(o, dict): return {str(k): limpio(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [limpio(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    return o


def stdout_es(f):
    """¿La salida estándar ya va a ese fichero? (routes_tia1s redirige stdout al mismo log: así no se duplican las líneas)."""
    try: return bool(f) and os.path.exists(f) and os.path.samestat(os.fstat(sys.stdout.fileno()), os.stat(f))
    except Exception: return False


class Registro:
    """Escribe en la salida estándar y (si hay fichero y la salida no va ya a él) en un log."""
    def __init__(self, fichero=None):
        self.f = None if stdout_es(fichero) else fichero
        if self.f: os.makedirs(os.path.dirname(self.f), exist_ok=True)
    def __call__(self, *a):
        m = time.strftime('%Y-%m-%d %H:%M:%S') + ' ' + ' '.join(str(x) for x in a); print(m, flush=True)
        if self.f:
            with open(self.f, 'a', encoding='utf-8') as h: h.write(m + '\n')


# ------------------------------------------------------------------------------------------------------------------- datos
def _npz_lista():
    """Días válidos del panel de la Fase 0 (LISTADO_GLOBAL_FASE0.json si existe; si no, los npz del directorio)."""
    from rutas import RAIZ
    f = RAIZ + '/logs_cloud/seg_fase0/LISTADO_GLOBAL_FASE0.json'
    if os.path.exists(f):
        L = json.load(open(f, encoding='utf-8')); return sorted(x['dia'] for x in L['filas'] if x['valido'])
    return sorted(os.path.basename(x)[:-4] for x in glob.glob(DIR_NPZ + '/*.npz'))


def _npz_cargar(dias=None, progreso=None):
    """ADAPTADOR provisional con la MISMA interfaz que tia1s_datos.cargar (A1): X de los 9 rasgos del npz + pe60 = caos_vivo.pe_rapida(medio)."""
    sys.path.insert(0, os.path.join(AQUI, '..', 'web_monitor')); import caos_vivo as CV
    dias = list(dias) if dias is not None else _npz_lista(); P = {k: [] for k in ('t_ms', 'dia', 'X', 'd1', 'd5', 'valido1', 'valido5', 'mid')}
    for d in dias:
        with np.load(os.path.join(DIR_NPZ, f'{d}.npz')) as z:
            n = len(z['T']); pe = CV.pe_rapida(z['mid']).astype(np.float32)
            P['t_ms'].append(z['T'].astype(np.int64)); P['dia'].append(np.full(n, np.datetime64(d, 'D'))); P['X'].append(np.hstack([z['X'].astype(np.float32), pe[:, None]]))
            for k in ('d1', 'd5', 'valido1', 'valido5', 'mid'): P[k].append(z[k])
        if progreso: progreso(len(P['t_ms']), len(dias))
    return {k: np.concatenate(v) for k, v in P.items()}


def fuente_datos(fuente, fuente_datos_pg='fase0_2023'):
    """(dias(), cargar(dias)) de PG (lector de A1, tia1s_datos) o del panel npz (adaptador)."""
    if fuente == 'npz': return _npz_lista, _npz_cargar
    import tia1s_datos as TD
    if hasattr(TD, 'RASGOS'): assert list(TD.RASGOS) == RASGOS, f'orden de rasgos distinto en tia1s_datos: {TD.RASGOS}'
    def dias_pg():
        try: return list(TD.dias(fuente=fuente_datos_pg))
        except TypeError: return list(TD.dias())
    return dias_pg, (lambda dias, progreso=None: TD.cargar(dias=dias, fuente=fuente_datos_pg, progreso=progreso))


def elegir_dias(todos, dias):
    """dias = número (los N MÁS RECIENTES) o lista explícita."""
    todos = list(todos)
    if isinstance(dias, (list, tuple)):
        s = {str(d)[:10] for d in dias}; return [d for d in todos if str(d)[:10] in s]
    return todos[-int(dias):] if dias else todos


def preparar_datos(D, T):
    """Códigos de día, finales de ventana válidos (T s contiguos del mismo día), etiquetas y máscara por fila."""
    t = np.asarray(D['t_ms'], np.int64); n = len(t)
    assert n == len(D['X']) and D['X'].shape[1] == len(RASGOS), f"X con forma {D['X'].shape}"
    assert (np.diff(t) > 0).all(), 'las filas deben venir ordenadas por tiempo y sin repetir'
    assert (t % 1000 == 0).all(), 't_ms debe ser un segundo exacto'
    uniq, prim, inv = np.unique(np.asarray(D['dia']), return_index=True, return_inverse=True)   # códigos de día en orden CRONOLÓGICO
    orden = np.argsort(t[prim], kind='stable'); rango = np.empty(len(orden), np.int32); rango[orden] = np.arange(len(orden))
    dcod = rango[inv.reshape(-1)]; t_dia = t[prim][orden]
    if 'dias' in D and np.issubdtype(uniq.dtype, np.integer): nombres = [str(D['dias'][int(u)])[:10] for u in uniq[orden]]   # A1: dia = índice en 'dias'
    else: nombres = [str(u)[:10] for u in uniq[orden]]
    ok = np.zeros(n, bool)
    if n >= T: ok[T - 1:] = (t[T - 1:] - t[:n - T + 1] == (T - 1) * 1000) & (dcod[T - 1:] == dcod[:n - T + 1])
    d1 = np.asarray(D['d1'], np.float32); v1 = np.asarray(D['valido1']).astype(bool) & np.isfinite(d1)
    lab = v1 & (d1 != 0)
    return {'t': t, 'dcod': dcod, 'nombres': nombres, 't_dia': t_dia, 'ok': ok, 'lab': lab, 'v1': v1, 'd1': d1,
            'Y': (d1 > 0).astype(np.float32), 'M': lab.astype(np.float32)}


def dividir_dias(ndias, t_dia_ms, f_tr=0.7, f_va=0.1):
    """Índices de días (en orden temporal) de entrenamiento, validación y prueba; embargo de 1 día si dos tramos son consecutivos."""
    n_va = max(1, int(round(ndias * f_va))); n_te = max(1, int(round(ndias * (1 - f_tr - f_va)))); n_tr = ndias - n_va - n_te
    assert n_tr >= 1, f'pocos días ({ndias})'
    tr, va, te = list(range(n_tr)), list(range(n_tr, n_tr + n_va)), list(range(n_tr + n_va, ndias))
    cal = np.asarray(t_dia_ms, np.int64) // 86_400_000; emb = {'aplicado': [], 'regla': 'si el hueco entre tramos es < 2 días de calendario se quita el primer día del tramo siguiente'}
    for a, b, nom in ((tr, va, 'entreno→validacion'), (va, te, 'validacion→prueba')):
        if len(b) > 1 and cal[b[0]] - cal[a[-1]] < 2: emb['aplicado'].append(nom); b.pop(0)
    emb['hueco_dias_entreno_validacion'] = int(cal[va[0]] - cal[tr[-1]]); emb['hueco_dias_validacion_prueba'] = int(cal[te[0]] - cal[va[-1]])
    return np.array(tr), np.array(va), np.array(te), emb


def ajustar_escalado(X, filas, rng, nmax=2_000_000):
    sub = filas if len(filas) <= nmax else np.sort(rng.choice(filas, nmax, replace=False))
    A = X[sub].astype(np.float64); mu = np.nanmean(A, 0); sd = np.nanstd(A, 0)
    mu = np.where(np.isfinite(mu), mu, 0.0); sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0)
    return mu.astype(np.float32), sd.astype(np.float32)


def aplicar_escalado(X, mu, sd, clip=CLIP_Z, en_sitio=False, trozo=1_000_000):
    """(X − mu) / sd en float32, NaN → 0, recorte a ±clip. La MISMA función la usa el predictor en vivo."""
    out = X if en_sitio else np.empty_like(X, dtype=np.float32)
    for a in range(0, len(X), trozo):
        z = (X[a:a + trozo].astype(np.float32, copy=False) - mu) / sd
        np.nan_to_num(z, copy=False, nan=0.0, posinf=clip, neginf=-clip); np.clip(z, -clip, clip, out=z); out[a:a + trozo] = z
    return out


def ventanas(X, fin, T):
    """[B, T, C]: filas fin − T + 1 … fin (la ventana TERMINA en g = fin)."""
    return torch.from_numpy(X[np.asarray(fin)[:, None] + np.arange(-T + 1, 1)[None, :]])


def resumen_ventanas(X, fin, T, trozo=50_000):
    """Rasgos de los rivales: última fila, media, desviación y última − primera de cada rasgo (4 × 10)."""
    out = []
    for a in range(0, len(fin), trozo):
        W = X[fin[a:a + trozo, None] + np.arange(-T + 1, 1)[None, :]]
        out.append(np.hstack([W[:, -1], W.mean(1), W.std(1), W[:, -1] - W[:, 0]]).astype(np.float32))
    return np.vstack(out) if out else np.zeros((0, 4 * X.shape[1]), np.float32)


# ------------------------------------------------------------------------------------------------------------------- red
def hacer_red(T, C=len(RASGOS)):
    """TIA-LIF-MS = tiafix_real.hacer_red('MS') con contexto T: RedTIAFix(enc_ln) + AtencionFix(CFG['F2'])."""
    red = TA.RedTIAFix(C, T=T, enc_ln=True); red.attn = TA.AtencionFix(TA.CFG['F2'], T=T); return red


def predecir(red, X, fin, T, lote=1024):
    red.eval(); out = []
    with torch.inference_mode():
        for a in range(0, len(fin), lote): out.append(torch.sigmoid(red(ventanas(X, fin[a:a + lote], T))).numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def bce_val(red, X, fin, Yt, T, lote=1024):
    red.eval(); L = []
    with torch.inference_mode():
        for a in range(0, len(fin), lote): L.append(red(ventanas(X, fin[a:a + lote], T)))
    lg = torch.cat(L); return float(F.binary_cross_entropy_with_logits(lg, Yt[torch.from_numpy(fin)])), torch.sigmoid(lg).numpy()


# ------------------------------------------------------------------------------------------------------------------- AUC y bootstrap por días
def preparar_auc(score, y):
    o = np.argsort(score, kind='mergesort'); s = score[o]; grp = np.r_[0, np.cumsum(s[1:] != s[:-1])]; return o, grp, y[o].astype(np.float64)


def auc_w(prep, w=None):
    """AUC con pesos por fila (empates = 1/2). Con w = None es la AUC habitual."""
    o, grp, yo = prep; wo = np.ones(len(o)) if w is None else w[o].astype(np.float64); ng = int(grp[-1]) + 1 if len(grp) else 0
    gp = np.bincount(grp, wo * yo, ng); gn = np.bincount(grp, wo * (1 - yo), ng); P, N = gp.sum(), gn.sum()
    if P <= 0 or N <= 0: return float('nan')
    return float((gp * (np.cumsum(gn) - gn + 0.5 * gn)).sum() / (P * N))


def auc(y, s): return auc_w(preparar_auc(np.asarray(s, np.float64), np.asarray(y)))


def bootstrap_dias(punt, y, dia, B, semilla, ref='tia'):
    """IC 95 % (percentiles) de cada AUC y de la diferencia pareada ref − rival, remuestreando DÍAS completos con reemplazo."""
    _, dpos = np.unique(dia, return_inverse=True); nd = int(dpos.max()) + 1; rng = np.random.default_rng(semilla)
    preps = {k: preparar_auc(np.asarray(v, np.float64), y) for k, v in punt.items()}; R = {k: [] for k in punt}
    for _ in range(B):
        w = np.bincount(rng.integers(0, nd, nd), minlength=nd)[dpos]
        for k, p in preps.items(): R[k].append(auc_w(p, w))
    R = {k: np.array(v) for k, v in R.items()}; ic = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
    res = {f'{k}_ic': ic(v) for k, v in R.items()}
    for k in punt:
        if k != ref: d = R[ref] - R[k]; res[f'dif_{k}_ic'] = ic(d); res[f'dif_{k}_frac_rep_menor_o_igual_0'] = float(np.mean(d <= 0))
    return res


def auc_por_tercil(punt, y, z, cortes):
    t = np.digitize(z, cortes); out = {}
    for j, nom in enumerate(('bajo', 'medio', 'alto')):
        m = t == j; out[nom] = {'n': int(m.sum()), **{k: (auc(y[m], v[m]) if m.sum() > 50 else None) for k, v in punt.items()}}
    out['cortes'] = [float(c) for c in cortes]; return out


# ------------------------------------------------------------------------------------------------------------------- entrenamiento
class Progreso:
    """Actualiza tia1s_entrenos (estado + progreso jsonb) o solo imprime (entreno_id None). Detecta estado = 'cancelar'."""
    def __init__(self, eid, log, cada_s=15.0):
        self.eid, self.log, self.cada, self.ult, self.c, self.t0 = eid, log, cada_s, 0.0, None, time.time()
        if eid is not None: self.c = conectar()
    def __call__(self, estado, forzar=False, **p):
        ahora = time.time()
        if not forzar and ahora - self.ult < self.cada: return
        self.ult = ahora; p = limpio(p); p['transcurrido_s'] = round(ahora - self.t0, 1)
        if self.c is None: self.log('PROGRESO', estado, json.dumps(p, ensure_ascii=False)); return
        for intento in (0, 1):
            try:
                with self.c.cursor() as cu:
                    cu.execute("UPDATE btc_cloud.tia1s_entrenos SET progreso = %s::jsonb, estado = CASE WHEN estado = 'cancelar' THEN estado ELSE %s END "
                               "WHERE id = %s RETURNING estado", (json.dumps(p), estado, self.eid)); r = cu.fetchone()
                if r and r[0] == 'cancelar': raise Cancelado('cancelado desde tia1s_entrenos')
                return
            except Cancelado: raise
            except Exception as e:                                                               # reconexión una vez; el progreso no debe tumbar el entreno
                self.log('aviso: no pude actualizar el progreso:', repr(e)[:200])
                try: self.c = conectar()
                except Exception: return
    def final(self, estado, error=None, progreso=None):
        if self.c is None: return
        with self.c.cursor() as cu:
            cu.execute("UPDATE btc_cloud.tia1s_entrenos SET estado = %s, fin = now(), error = %s, progreso = COALESCE(%s::jsonb, progreso) WHERE id = %s",
                       (estado, error, json.dumps(limpio(progreso)) if progreso is not None else None, self.eid))


def versiones():
    import sklearn, platform
    v = {'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__, 'sklearn': sklearn.__version__}
    try:
        import psycopg2; v['psycopg2'] = psycopg2.__version__.split()[0]
    except Exception: pass
    return v


def entrenar_modelo(par, log, prog, salida=None, registrar=False, entreno_id=None):
    """Tubería completa: cargar → dividir por días → escalar con ENTRENAMIENTO → entrenar con parada temprana → evaluar en PRUEBA frente a rivales →
    artefactos (+ fila en tia1s_modelos si registrar). Devuelve (dir_salida, metricas, modelo_id)."""
    P = {**DEFECTO, **{k: v for k, v in (par or {}).items() if v is not None}}; T = int(P['T']); sem = int(P['semilla'])
    torch.manual_seed(sem); np.random.seed(sem % 2 ** 32); rng = np.random.default_rng(sem); torch.set_num_threads(int(P['hilos']))
    t_ini = time.time(); recursos.RAM_MAX_MB = 16000
    # ---------------------------------------------------------------- 1. carga
    prog('cargando', forzar=True, fase='cargando', pct=1, epoca=0, epocas=int(P['epocas']))
    dias_fn, cargar_fn = fuente_datos(P['fuente'], P['fuente_datos']); todos = dias_fn(); sel = elegir_dias(todos, P['dias'])
    if len(sel) < 3: raise RuntimeError(f"hacen falta al menos 3 días (hay {len(sel)} de {len(todos)} en la fuente {P['fuente']})")
    log(f"cargando {len(sel)} días ({str(sel[0])[:10]} → {str(sel[-1])[:10]}) de la fuente {P['fuente']}")
    t_c0 = time.time()
    def prog_carga(k, n):
        r = (time.time() - t_c0) / max(k, 1) * (n - k)
        prog('cargando', fase='cargando', pct=1 + 8 * k / max(n, 1), epoca=0, epocas=int(P['epocas']), dias_cargados=k, dias_total=n,
             eta_s=r + 60 * float(P['presupuesto_min']) * 0.8 + 300)
    D = cargar_fn(sel, progreso=prog_carga); X = np.ascontiguousarray(D['X'], dtype=np.float32)
    log(f'cargados {len(X):,} segundos en {time.time() - t_c0:.0f} s')
    huella = {'fuente': P['fuente'], 'fuente_datos': P['fuente_datos'] if P['fuente'] == 'pg' else DIR_NPZ, 'n_filas': int(len(X)),
              't_ms_min': int(np.min(D['t_ms'])), 't_ms_max': int(np.max(D['t_ms'])), 'dias': [str(d)[:10] for d in sel],
              'sha256_t_ms_X_d1_valido1': sha_bytes(np.asarray(D['t_ms'], np.int64), X, np.asarray(D['d1'], np.float32), np.asarray(D['valido1'], bool))}
    S = preparar_datos(D, T); obi_crudo = np.asarray(D['X'][:, I_OBI], np.float32).copy(); vol_crudo = np.asarray(D['X'][:, I_VOL], np.float32).copy()
    del D
    nd = len(S['nombres']); tr_d, va_d, te_d, emb = dividir_dias(nd, S['t_dia']); nom_dia = S['nombres']
    cand = S['ok'] & S['lab']; dd = S['dcod']
    f_tr, f_va, f_te = (np.flatnonzero(cand & np.isin(dd, x)) for x in (tr_d, va_d, te_d))
    log(f'filas {len(X):,} | finales de ventana etiquetados: entreno {len(f_tr):,}, validación {len(f_va):,}, prueba {len(f_te):,} | embargo {emb}')
    if min(len(f_tr), len(f_va), len(f_te)) == 0: raise RuntimeError('algún tramo sin filas etiquetadas')
    mu, sd = ajustar_escalado(X, f_tr, rng)                                                 # SOLO entrenamiento
    aplicar_escalado(X, mu, sd, CLIP_Z, en_sitio=True)
    Yt, Mt = torch.from_numpy(S['Y']), torch.from_numpy(S['M'])
    # ---------------------------------------------------------------- 2. entrenamiento (régimen de tiafix_real.entrenar, BASE)
    torch.manual_seed(sem); red = hacer_red(T)
    n_pos = float(S['Y'][f_tr].sum()); wn, wp = len(f_tr) / (2.0 * (len(f_tr) - n_pos)), len(f_tr) / (2.0 * n_pos)
    din = [p for n, p in red.named_parameters() if n.split('.')[-1] in T2.DIN]; sin_wd = [p for n, p in red.named_parameters() if '.w_q.' in n or '.w_k.' in n]
    ids = {id(p) for p in din + sin_wd}; resto = [p for p in red.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{'params': din + sin_wd, 'weight_decay': 0.0}, {'params': resto, 'weight_decay': T2.WD}], lr=T2.LR)
    fv = np.sort(rng.choice(f_va, min(int(P['n_val']), len(f_va)), replace=False))
    E, L, pres = int(P['epocas']), int(P['lote']), float(P['presupuesto_min']) * 60; nv = min(int(P['ventanas']), len(f_tr))
    mejor, est, sin, hist, t_tr0, vps, ep_mejor = 1e9, None, 0, [], time.time(), None, None
    off = np.arange(-T + 1, 1)[None, :]
    for ep in range(E):
        red.train(); t0 = time.time(); q = rng.choice(f_tr, nv, replace=False); Ls, nb, corte = 0.0, 0, False
        for j in range(0, nv, L):
            qb = q[j:j + L]; w_ = qb[:, None] + off
            opt.zero_grad(); lo = HT.perdida_mascara(red, ventanas(X, qb, T), Yt[w_], Mt[w_], wn, wp, True); lo.backward()
            torch.nn.utils.clip_grad_norm_(red.parameters(), T2.CLIP); opt.step(); T2.proyectar_schur(red); red.attn.proyectar()
            Ls += float(lo.detach()) * len(qb); nb += len(qb)
            v_s = nb / max(time.time() - t0, 1e-6); hecho = (ep * nv + nb) / (E * nv)
            prog('entrenando', fase='entrenando', epoca=ep + 1, epocas=E, loss_tr=Ls / nb, loss_val=hist[-1]['loss_val'] if hist else None,
                 auc_val=hist[-1]['auc_val'] if hist else None, pct=10 + 75 * hecho, ventanas_s=v_s,
                 eta_s=min((E * nv - ep * nv - nb) / v_s, max(pres - (time.time() - t_tr0), 0)) + 300)
            if time.time() - t_tr0 > pres: corte = True; log(f'presupuesto de {pres / 60:.0f} min agotado en la época {ep + 1} ({nb} ventanas)'); break
        lv, pv = bce_val(red, X, fv, Yt, T); av = auc(S['Y'][fv], pv); vps = nb / max(time.time() - t0, 1e-6)
        hist.append({'ep': ep + 1, 'loss_tr': Ls / max(nb, 1), 'loss_val': lv, 'auc_val': av, 'ventanas': nb, 's': round(time.time() - t0, 1)})
        log(f"época {ep + 1}/{E} loss_tr {Ls / max(nb, 1):.5f} loss_val {lv:.5f} auc_val {av:.4f} {time.time() - t0:.0f}s ({vps:.0f} ventanas/s)")
        mejora = lv < mejor - 1e-5
        if mejora: mejor, est, sin, ep_mejor = lv, {k: v.clone() for k, v in red.state_dict().items()}, 0, ep + 1
        else: sin += 1
        t_ep = time.time() - t0; rest = pres - (time.time() - t_tr0)
        prog('entrenando', forzar=True, fase='entrenando', epoca=ep + 1, epocas=E, loss_tr=Ls / max(nb, 1), loss_val=lv, auc_val=av,
             pct=10 + 75 * (ep + 1) / E, eta_s=min((E - ep - 1) * t_ep, max(rest, 0)) + 300, ventanas_s=vps, mejor_epoca=ep_mejor, historial=hist)
        if sin >= int(P['paciencia']): log('parada temprana'); break
        if corte or (ep + 1 < E and rest < 0.8 * t_ep): log('sin tiempo para otra época dentro del presupuesto'); break
    t_entreno = time.time() - t_tr0
    if est is None: raise RuntimeError(f'ninguna época dio una pérdida de validación finita: {hist}')
    red.load_state_dict(est); red.eval()
    # ---------------------------------------------------------------- 3. evaluación en PRUEBA (mismas filas para todos)
    prog('evaluando', forzar=True, fase='evaluando', epoca=len(hist), epocas=E, loss_val=mejor, auc_val=hist[ep_mejor - 1]['auc_val'], pct=86, eta_s=240)
    fte = f_te if len(f_te) <= int(P['n_prueba_max']) else np.sort(rng.choice(f_te, int(P['n_prueba_max']), replace=False))
    yte = S['Y'][fte].astype(int); log(f'prueba: {len(fte):,} filas de {len(te_d)} días')
    p_tia = predecir(red, X, fte, T)
    prog('evaluando', forzar=True, fase='evaluando', epoca=len(hist), epocas=E, pct=90, eta_s=180)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.ensemble import ExtraTreesClassifier
    Rte = resumen_ventanas(X, fte, T)
    fl = np.sort(rng.choice(f_tr, min(int(P['n_rival_log']), len(f_tr)), replace=False)); Rl = resumen_ventanas(X, fl, T)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(Rl, S['Y'][fl].astype(int)); p_log = lr.predict_proba(Rte)[:, 1]; del Rl
    fe = np.sort(rng.choice(f_tr, min(int(P['n_rival_et']), len(f_tr)), replace=False)); Re = resumen_ventanas(X, fe, T)
    et = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=50, max_features='sqrt', n_jobs=int(P['hilos']), random_state=sem).fit(Re, S['Y'][fe].astype(int))
    p_et = et.predict_proba(Rte)[:, 1]; del Re, et
    prog('evaluando', forzar=True, fase='evaluando', epoca=len(hist), epocas=E, pct=95, eta_s=60)
    punt = {'tia': p_tia, 'logistica': p_log, 'et': p_et, 'obi': obi_crudo[fte].astype(np.float64)}
    A = {k: auc(yte, v) for k, v in punt.items()}
    bs = bootstrap_dias(punt, yte, dd[fte], int(P['bootstrap']), sem + 7)
    vte = np.flatnonzero(S['ok'] & S['v1'] & np.isin(dd, te_d))
    ftr_s = np.sort(rng.choice(f_tr, min(500_000, len(f_tr)), replace=False))
    c_obi = np.quantile(np.abs(obi_crudo[ftr_s]), [1 / 3, 2 / 3]); c_vol = np.nanquantile(vol_crudo[ftr_s], [1 / 3, 2 / 3])
    met = {'auc_prueba': A['tia'], 'auc_logistica': A['logistica'], 'auc_et': A['et'], 'auc_obi': A['obi'],
           'auc_prueba_ic': bs['tia_ic'], 'auc_logistica_ic': bs['logistica_ic'], 'auc_et_ic': bs['et_ic'], 'auc_obi_ic': bs['obi_ic'],
           **{f'dif_{k}': A['tia'] - A[k] for k in ('logistica', 'et', 'obi')},
           **{f'dif_{k}_ic': bs[f'dif_{k}_ic'] for k in ('logistica', 'et', 'obi')},
           **{f'dif_{k}_frac_rep_menor_o_igual_0': bs[f'dif_{k}_frac_rep_menor_o_igual_0'] for k in ('logistica', 'et', 'obi')},
           'bootstrap': {'replicas': int(P['bootstrap']), 'unidad': 'día completo', 'semilla': sem + 7, 'ic': 'percentil 95 %',
                         'comparaciones': 'TIA − {logística, ET, regla OBI} pareadas en los mismos segundos; 3 comparaciones SIN corrección por '
                                          'comparaciones múltiples (exploratorio)'},
           'n_prueba': int(len(fte)), 'n_prueba_total': int(len(f_te)), 'dias_prueba': [nom_dia[k] for k in te_d],
           'dias_validacion': [nom_dia[k] for k in va_d], 'dias_entreno': [nom_dia[k] for k in tr_d], 'embargo': emb,
           'frac_sin_cambio': float(np.mean(S['d1'][vte] == 0)) if len(vte) else None, 'n_validas_prueba': int(len(vte)),
           'frac_sube_prueba': float(yte.mean()), 'acierto_prueba': float(np.mean((p_tia > 0.5) == (yte == 1))),
           'auc_por_tercil_obi_abs': auc_por_tercil(punt, yte, np.abs(obi_crudo[fte]), c_obi),
           'auc_por_tercil_vol60': auc_por_tercil(punt, yte, np.nan_to_num(vol_crudo[fte], nan=-1.0), c_vol),
           'nota_terciles': 'cortes de los terciles medidos en filas de ENTRENAMIENTO (descriptivo)',
           'n_rival_logistica': int(len(fl)), 'n_rival_et': int(len(fe)), 'rasgos_rivales': 'última fila, media, desviación y última − primera de los 10 rasgos',
           'epocas_hechas': len(hist), 'mejor_epoca': ep_mejor, 'loss_val_mejor': mejor, 'auc_val_mejor': hist[ep_mejor - 1]['auc_val'], 'historial': hist,
           'tiempo_entreno_s': round(t_entreno, 1), 'tiempo_total_s': round(time.time() - t_ini, 1), 'ventanas_por_s': vps,
           'n_entreno_candidatas': int(len(f_tr)), 'n_val': int(len(fv))}
    log('PRUEBA', json.dumps({k: met[k] for k in ('auc_prueba', 'auc_logistica', 'auc_et', 'auc_obi', 'auc_prueba_ic', 'dif_et', 'dif_et_ic', 'n_prueba')}))
    # ---------------------------------------------------------------- 4. artefactos (+ registro)
    cfg = {'variante': VARIANTE, 'arquitectura': 'tiafix_atencion.RedTIAFix(enc_ln=True) + AtencionFix(CFG["F2"]) (= tiafix_real MS)', 'T': T, 'C': len(RASGOS),
           'rasgos': RASGOS, 'clip_z': CLIP_Z, 'TS': T2.TS, 'DM': T2.DM, 'NH': T2.NH, 'KR': T2.KR, 'objetivo': 'signo de d1 (medio g → g+1), filas valido1 y d1 ≠ 0',
           'parametros': P, 'entreno_id': entreno_id, 'versiones': versiones(), 'lote': L, 'lr': T2.LR, 'wd': T2.WD, 'perdida': 'h1min_tia.perdida_mascara (BASE)'}
    mid_ = None; conn = None
    if registrar:
        conn = conectar(autocommit=False)
        with conn.cursor() as cu: cu.execute("SELECT nextval('btc_cloud.tia1s_modelos_id_seq')"); mid_ = int(cu.fetchone()[0])
    sal = salida or os.path.join(DIR_MODELOS, f'modelo_{mid_}' if mid_ is not None else time.strftime('local_%Y%m%d_%H%M%S'))
    os.makedirs(sal, exist_ok=True); cfg['modelo_id'] = mid_
    torch.save(est, os.path.join(sal, 'pesos.pt'))
    json.dump({'rasgos': RASGOS, 'mu': [float(v) for v in mu], 'sd': [float(v) for v in sd], 'clip': CLIP_Z, 'ajustado_en': 'filas de entrenamiento'},
              open(os.path.join(sal, 'escalado.json'), 'w', encoding='utf-8'), indent=1)
    json.dump(limpio(cfg), open(os.path.join(sal, 'config.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    json.dump(limpio(met), open(os.path.join(sal, 'metricas.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    man = {'archivos': {f: sha_fichero(os.path.join(sal, f)) for f in ('pesos.pt', 'escalado.json', 'config.json', 'metricas.json')},
           'datos': huella, 'versiones': cfg['versiones'], 'semilla': sem, 'creado_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    json.dump(man, open(os.path.join(sal, 'manifiesto.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    sha_p = man['archivos']['pesos.pt']
    if registrar:
        try:
            with conn.cursor() as cu:
                cu.execute('UPDATE btc_cloud.tia1s_modelos SET activo = false WHERE activo')
                cu.execute('INSERT INTO btc_cloud.tia1s_modelos (id, entreno_id, ruta, sha256, config, metricas, activo) VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb, true)',
                           (mid_, entreno_id, sal.replace('\\', '/'), sha_p, json.dumps(limpio(cfg)), json.dumps(limpio(met))))
            conn.commit()
        finally: conn.close()
        log(f'modelo registrado: id {mid_} (activo) en {sal}')
    met_res = {k: met[k] for k in ('auc_prueba', 'auc_logistica', 'auc_et', 'auc_obi', 'n_prueba', 'tiempo_total_s')}
    prog('hecho', forzar=True, fase='hecho', epoca=len(hist), epocas=E, pct=100, eta_s=0, modelo_id=mid_, metricas=met_res, mejor_epoca=ep_mejor, historial=hist)
    return sal, met, mid_


# ------------------------------------------------------------------------------------------------------------------- CLI
def cmd_entrenar(eid):
    import tiafix_real_candidata as TC
    log = Registro(f'{DIR_LOGS}/tia1s_entreno_{eid}.log'); prog = Progreso(eid, log)
    try:
        recursos.limitar()
        with prog.c.cursor() as cu:
            cu.execute("UPDATE btc_cloud.tia1s_entrenos SET estado = 'cargando', pid = %s, error = NULL WHERE id = %s RETURNING parametros", (os.getpid(), eid))
            r = cu.fetchone()
        if r is None: raise SystemExit(f'no existe tia1s_entrenos.id = {eid}')
        par = r[0] or {}
        oc = TC.ocupados(); log(f'entreno {eid}: parámetros {json.dumps(par)} | procesos de trabajo en la PC: {oc}')
        if oc > TC.TOPE_GLOBAL: raise RuntimeError(f'la PC ya tiene {oc} procesos de trabajo (tope {TC.TOPE_GLOBAL})')
        sal, met, mid_ = entrenar_modelo(par, log, prog, registrar=True, entreno_id=eid)
        prog.final('hecho')
        log('ENTRENO_OK', eid, 'modelo', mid_, sal)
    except Cancelado as e:
        log('cancelado:', e); prog.final('cancelado', error='cancelado por el usuario')
    except BaseException as e:
        tb = traceback.format_exc(); log('ERROR', tb)
        try: prog.final('error', error=(repr(e) + '\n' + tb)[-4000:])
        except Exception: pass
        raise SystemExit(1)


def main():
    for h in (sys.stdout, sys.stderr):
        try: h.reconfigure(encoding='utf-8', errors='replace')
        except Exception: pass
    ap = argparse.ArgumentParser(description='TIA-LIF-MS a 1 segundo: entrenar y registrar')
    sp = ap.add_subparsers(dest='cmd', required=True)
    a = sp.add_parser('entrenar'); a.add_argument('--entreno-id', type=int, required=True)
    b = sp.add_parser('entrenar-local')
    for k in ('dias', 'epocas', 'T', 'ventanas', 'lote', 'semilla', 'n_val', 'n_prueba_max', 'hilos', 'bootstrap', 'n_rival_log', 'n_rival_et'):
        b.add_argument(f'--{k}', type=int)
    b.add_argument('--presupuesto_min', type=float); b.add_argument('--fuente', choices=('pg', 'npz')); b.add_argument('--salida'); b.add_argument('--registrar', action='store_true')
    sp.add_parser('humo')
    A = ap.parse_args()
    if A.cmd == 'entrenar': cmd_entrenar(A.entreno_id)
    elif A.cmd == 'entrenar-local':
        par = {k: getattr(A, k) for k in DEFECTO if hasattr(A, k) and getattr(A, k) is not None}; log = Registro(f'{DIR_LOGS}/tia1s_entreno_local.log')
        sal, met, mid_ = entrenar_modelo(par, log, Progreso(None, log, cada_s=60), salida=A.salida, registrar=A.registrar)
        log('ENTRENO_LOCAL_OK', sal, json.dumps({k: met[k] for k in ('auc_prueba', 'auc_logistica', 'auc_et', 'auc_obi', 'n_prueba')}))
    elif A.cmd == 'humo':
        log = Registro(None); sal = os.path.join(DIR_MODELOS, 'humo')
        par = dict(fuente='npz', dias=3, epocas=1, ventanas=512, lote=64, n_val=512, n_prueba_max=3000, bootstrap=50, n_rival_log=5000, n_rival_et=3000, hilos=4, presupuesto_min=5)
        sal, met, _ = entrenar_modelo(par, log, Progreso(None, log, cada_s=30), salida=sal)
        print('HUMO_OK', sal, json.dumps({k: met[k] for k in ('auc_prueba', 'auc_logistica', 'auc_et', 'auc_obi', 'n_prueba', 'tiempo_total_s')}), flush=True)


if __name__ == '__main__':
    main()
