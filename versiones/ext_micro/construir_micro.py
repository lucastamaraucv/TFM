"""Rejilla de 100 ms por dia a partir de los ficheros originales de Binance que ya estan en el disco (bookTicker y aggTrades, BTCUSDT futuros).
Solo los 232 dias del panel <= 2024-01-13: la prueba congelada no se abre. No descarga ni modifica nada; escribe en C:/datos_tslif/micro100/<dia>.npy.
Fila k (0 ... 864 000) = borde e_k = t0 + 100 k ms. Estado = ultima actualizacion valida de tiempo ESTRICTAMENTE < e_k; sumas = sucesos con e_{k-1} <= t < e_k. Nada de e_k en adelante.
El libro se ordena por update_id (algunos ficheros traen dos tramos intercalados). Validez: ap > bp, bq > 0, aq > 0, dentro del dia (la misma del panel).
Canales (float32, sin transformar): ver CANALES. OFI = Cont, Kukanov y Stoikov (2014), en BTC, sumado por suceso.
Uso: python construir_micro.py uno <dia> | todos <procesos>"""
import sys, os, glob, time, zipfile, json, hashlib
import numpy as np, numba as nb
RAW, SAL, TICK, NK = 'C:/datos_tslif/raw', 'C:/datos_tslif/micro100', .1, 864_000; HASTA = '2024-01-13'
CANALES = ('medio', 'bq', 'aq', 'spr', 'ofi', 'nact', 'nsube', 'nbaja', 'obi_med', 'vcompra', 'vventa', 'ncompra', 'nventa', 'edad_mov')   # medio y spr en medios ticks y ticks; edad_mov = ms desde el ultimo cambio del medio


@nb.njit(cache=True, nogil=True)
def leer(b, n, ncol, out, fila, maxf):
    """Interpreta lineas completas de numeros separados por comas ('true' = 1, 'false' = 0). Devuelve (filas, bytes consumidos)."""
    i, ini = 0, 0
    while i < n:
        j = i
        while j < n and b[j] != 10: j += 1
        if j >= n: break
        c0 = b[i]
        if 48 <= c0 <= 57:                                                               # salta la cabecera
            col, m, dec, punto, neg = 0, 0, 0, False, False; boole = -1
            for k in range(i, j + 1):
                c = b[k]
                if c == 44 or c == 10 or c == 13:
                    if col < ncol: out[fila, col] = boole if boole >= 0 else (m / 10.**dec if dec else float(m))
                    col += 1; m, dec, punto, boole = 0, 0, False, -1
                    if c != 44: break
                elif 48 <= c <= 57:
                    if dec < 9: m = m * 10 + (c - 48); dec += 1 if punto else 0
                elif c == 46: punto = True
                elif boole < 0 and (c == 116 or c == 84): boole = 1
                elif boole < 0 and (c == 102 or c == 70): boole = 0
            fila += 1
            if fila >= maxf: return fila, j + 1
        i = j + 1; ini = i
    return fila, ini


def tabla(ruta, ncol, tam=1 << 26):
    """Lee el CSV comprimido por trozos. Los identificadores caben exactos en float64 (< 2^53)."""
    z = zipfile.ZipFile(ruta); inf = z.infolist()[0]; partes, resto = [], b''
    with z.open(inf) as h:
        while True:
            t = h.read(tam)
            if not t and not resto: break
            fin = not t; buf = resto + t + (b'\n' if fin else b''); a = np.frombuffer(buf, np.uint8); mx = len(a) // 25 + 2; o = np.empty((mx, ncol)); n, usado = leer(a, len(a), ncol, o, 0, mx); partes.append(o[:n].copy()); resto = buf[usado:] if not fin else b''
            if fin: break
    return np.concatenate(partes)


@nb.njit(cache=True, nogil=True)
def rejilla(t, bp, bq, ap, aq, tt, tq, tm, nk, out):
    """t, tt en ms desde t0, ya ordenados. out [nk+1, 14]. bp/ap en ticks enteros."""
    n, i, j = len(t), 0, 0; pb = pa = 0.; qb = qa = 0.; hay = False; tmov = -1.; med = np.nan
    for k in range(nk + 1):
        e = 100 * k; ofi = 0.; na = ns = nbj = 0; so = 0.; vb = vs = 0.; cb = cs = 0
        while i < n and t[i] < e:
            if hay:
                o = 0.
                if bp[i] >= pb: o += bq[i]
                if bp[i] <= pb: o -= qb
                if ap[i] <= pa: o -= aq[i]
                if ap[i] >= pa: o += qa
                ofi += o; m = bp[i] + ap[i]
                if m > med: ns += 1; tmov = t[i]
                elif m < med: nbj += 1; tmov = t[i]
                med = m
            else: med = bp[i] + ap[i]; hay = True
            pb, pa, qb, qa = bp[i], ap[i], bq[i], aq[i]; na += 1; so += (qb - qa) / (qb + qa); i += 1
        while j < len(tt) and tt[j] < e:
            if tm[j] > .5: vs += tq[j]; cs += 1
            else: vb += tq[j]; cb += 1
            j += 1
        r = out[k]
        if hay:
            r[0] = med; r[1] = qb; r[2] = qa; r[3] = pa - pb; r[8] = so / na if na else (qb - qa) / (qb + qa); r[13] = e - tmov if tmov >= 0 else 60000.
        else: r[0] = r[1] = r[2] = r[3] = r[8] = r[13] = np.nan
        r[4] = ofi; r[5] = na; r[6] = ns; r[7] = nbj; r[9] = vb; r[10] = vs; r[11] = cb; r[12] = cs


def dias():
    d = sorted(os.path.basename(f)[:10] for c in ('seg_fase0', 'seg_impares') for f in glob.glob(f'C:/datos_tslif/{c}/*.npz')); d = [x for x in d if x <= HASTA]; assert len(d) == len(set(d)) == 232; return d


def dia(dd):
    assert dd <= HASTA; f = f'{SAL}/{dd}.npy'
    if os.path.exists(f) and os.path.exists(f[:-4] + '.json'): return dd, 0., 'ya'
    te = time.time(); t0 = int(np.datetime64(dd).astype('datetime64[ms]').astype(np.int64))
    b = tabla(f'{RAW}/bookTicker/BTCUSDT/BTCUSDT-bookTicker-{dd}.zip', 6); n0 = len(b); t = b[:, 5] - t0; ok = (b[:, 3] > b[:, 1]) & (b[:, 2] > 0) & (b[:, 4] > 0) & (t >= 0) & (t < 86_400_000); b = b[ok]; t = t[ok]
    u = b[:, 0]; ret_id = int((np.diff(u) < 0).sum()); o = np.argsort(u, kind='stable'); t = t[o]; ret_t = int((np.diff(t) < 0).sum())
    if ret_t: o2 = np.argsort(t, kind='stable'); t = t[o2]; o = o[o2]                   # a igual tiempo manda el update_id
    bp, bq, ap, aq = np.rint(b[o, 1] / TICK), b[o, 2], np.rint(b[o, 3] / TICK), b[o, 4]; del b, o, u
    a = tabla(f'{RAW}/aggTrades/BTCUSDT/BTCUSDT-aggTrades-{dd}.zip', 7); tt = a[:, 5] - t0; o = np.argsort(tt, kind='stable'); out = np.empty((NK + 1, len(CANALES)), np.float32)
    rejilla(t, bp, bq, ap, aq, tt[o], a[o, 2], a[o, 6], NK, out); np.save(f + '.tmp.npy', out); os.replace(f + '.tmp.npy', f)
    json.dump({'dia': dd, 'actualizaciones': n0, 'validas': int(ok.sum()), 'retrocesos_id': ret_id, 'retrocesos_t_tras_id': ret_t, 'trades': len(a), 'segundos': round(time.time() - te, 1)}, open(f[:-4] + '.json', 'w')); return dd, time.time() - te, 'ok'


if __name__ == '__main__':
    if sys.argv[1] == 'uno': print(dia(sys.argv[2]))
    else:
        from multiprocessing import Pool
        L = dias()
        with Pool(int(sys.argv[2]), maxtasksperchild=8) as p:
            for i, r in enumerate(p.imap_unordered(dia, L)): print(time.strftime('%H:%M:%S'), i + 1, len(L), r, flush=True)
        print('FIN_CONSTRUIR', flush=True)
