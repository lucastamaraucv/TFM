"""Constructor de la malla de 1 s para los dias NO usados (impares) - evaluacion V5. REUTILIZA sin cambios las funciones congeladas de seg_fase0.py
(malla_ext, leer_trades, motivo_rechazo_trades, mascara, sha_fichero, rutas_dia) y libro_artefactos.leer_libro; no usa PostgreSQL (el registro de sha256 de
btc_cloud.archivos no esta disponible en este PC: se calculan y guardan los sha256 locales de los zip) y aplica la regla de dia DEFECTUOSO de H-L2H
(tiempos del bookTicker no crecientes). Regla de aggTrades: tolerancia cero, la misma de seg_fase0.
Modos:
  control DIA [DIA ...]     reconstruye dias PARES ya existentes en una carpeta aparte y compara bit a bit con C:/datos_tslif/seg_fase0 (validacion del constructor)
  impares                   construye todos los dias de la materia prima que NO tienen npz ni manifiesto en seg_fase0 -> C:/datos_tslif/seg_impares
Uso: C:/venvs/tialifms/Scripts/python.exe construir_impares.py control 2023-05-18 2023-12-10
"""
import sys, os, json, time
sys.path.insert(0, 'C:/tscmp/v5/code/cloud'); sys.path.insert(0, 'C:/tscmp/v5/code/web_monitor')
import recursos
import numpy as np, pandas as pd
import libro_artefactos as LA
import hl2h_bookticker as H
import seg_fase0 as S

RAW = S.RAW; HS = S.HS; NS = S.NS
SAL_IMP = 'C:/datos_tslif/seg_impares'; SAL_CTL = 'C:/tscmp/v5/control'; REF = 'C:/datos_tslif/seg_fase0'


def libro_verificado(rl):
    """Mismo recorrido que LA.leer_libro, con la regla DEFECTUOSO de H-L2H: tiempos no crecientes (dentro del trozo o entre trozos)."""
    ult = -1
    for c in LA.leer_libro(rl):
        t = c['t']
        if len(t):
            if t[0] < ult or (np.diff(t) < 0).any(): raise H.DiaDefectuoso('tiempos no crecientes')
            ult = t[-1]
        yield c


def construir_dia(dd, sal):
    dd = str(dd); fo, fm = os.path.join(sal, f'{dd}.npz'), os.path.join(sal, f'{dd}.json')
    if os.path.exists(fm) and not os.path.exists(fo):                                              # dia ya excluido: se conserva el manifiesto
        try:
            if 'excluido' in json.load(open(fm, encoding='utf-8')): return 'omitido(excluido)'
        except Exception: pass
    if os.path.exists(fo) and os.path.exists(fm):
        try:
            if S.sha_fichero(fo) == json.load(open(fm, encoding='utf-8')).get('sha256_npz'): return 'omitido(valido)'
        except Exception: pass
    t0w = time.time(); nl, nt, rl, rt = S.rutas_dia(dd)
    if not (os.path.exists(rl) and os.path.exists(rt)): return 'sin materia prima'
    t0 = int(pd.Timestamp(dd, tz='UTC').value // 10 ** 6)
    man = {'dia': dd, 'sha256_bookTicker': S.sha_fichero(rl), 'sha256_aggTrades': S.sha_fichero(rt), 'constructor': 'construir_impares.py sobre seg_fase0.malla_ext (congelado)'}
    tt, sq, ctl = S.leer_trades(rt, t0); man['controles_aggTrades'] = ctl; mot = S.motivo_rechazo_trades(ctl)
    if mot: man['excluido'] = mot
    else:
        try: X, mid, ex = S.malla_ext(libro_verificado(rl), tt, sq, t0)
        except H.DiaDefectuoso as e: man['excluido'] = 'bookTicker defectuoso: ' + str(e)
    os.makedirs(sal, exist_ok=True)
    if 'excluido' not in man:
        val = {h: S.mascara(X, mid, ex['edad'], h) for h in HS}; tmp = fo[:-4] + '_tmp.npz'
        np.savez(tmp, X=X.astype(np.float32), mid=mid, bid=ex['bid'], ask=ex['ask'], edad=ex['edad'], T=ex['T'], **{f'd{h}': ex['dh'][h].astype(np.float32) for h in HS}, **{f'valido{h}': val[h] for h in HS})
        os.replace(tmp, fo)
        man.update({'sha256_npz': S.sha_fichero(fo), 'actualizaciones': ex['actualizaciones'], 'validas': ex['validas'], 'filas_validas_por_h': {str(h): int(val[h].sum()) for h in HS},
                    'empates_por_h': {str(h): int(((ex['dh'][h] == 0) & val[h]).sum()) for h in HS}, 'segundos': round(time.time() - t0w, 1)})
    json.dump(man, open(fm + '.tmp', 'w'), indent=1); os.replace(fm + '.tmp', fm)
    return man['excluido'] if 'excluido' in man else f"valido h1={man['filas_validas_por_h']['1']} {man['segundos']}s"


def dias_materia_prima():
    a = {x[len('BTCUSDT-bookTicker-'):-4] for x in os.listdir(os.path.join(RAW, 'bookTicker', 'BTCUSDT')) if x.endswith('.zip')}
    b = {x[len('BTCUSDT-aggTrades-'):-4] for x in os.listdir(os.path.join(RAW, 'aggTrades', 'BTCUSDT')) if x.endswith('.zip')}
    return sorted(a & b)


def control(dias):
    """Reconstruye dias pares existentes y exige igualdad bit a bit con los npz de referencia."""
    ok_todo = True
    for dd in dias:
        r = construir_dia(dd, SAL_CTL); a, b = np.load(f'{SAL_CTL}/{dd}.npz'), np.load(f'{REF}/{dd}.npz')
        igual = set(a.files) == set(b.files) and all(np.array_equal(a[k], b[k], equal_nan=(a[k].dtype.kind == 'f')) for k in b.files)
        ma, mb = json.load(open(f'{SAL_CTL}/{dd}.json', encoding='utf-8')), json.load(open(f'{REF}/{dd}.json', encoding='utf-8'))
        hash_ent = (ma['sha256_bookTicker'], ma['sha256_aggTrades']) == (mb['sha256_bookTicker'], mb['sha256_aggTrades'])
        print(dd, '|', r, '| npz IGUAL bit a bit:', igual, '| sha256 de entradas = manifiesto de referencia:', hash_ent, '| sha256 npz igual:', ma.get('sha256_npz') == mb.get('sha256_npz'), flush=True)
        ok_todo &= igual and hash_ent
    print('CONTROL_OK' if ok_todo else 'CONTROL_FALLA', flush=True); return ok_todo


def impares():
    ya = {x[:10] for x in os.listdir(REF) if x[:4].isdigit()}
    lista = [d for d in dias_materia_prima() if d not in ya]
    print('dias materia prima:', len(dias_materia_prima()), '| ya en seg_fase0:', len(ya), '| a construir:', len(lista), flush=True)
    res = {}
    for dd in lista:
        r = construir_dia(dd, SAL_IMP); res[dd] = r; print(dd, r, f'RAM {recursos.ram_mb():.0f} MB', flush=True); recursos.vigilar(dd)
    print('FIN_IMPARES', sum(1 for v in res.values() if str(v).startswith('valido') or v == 'omitido(valido)'), 'validos de', len(res), flush=True)


if __name__ == '__main__':
    recursos.limitar(); m = sys.argv[1]
    if m == 'control': sys.exit(0 if control(sys.argv[2:]) else 1)
    elif m == 'impares': impares()
    else: raise SystemExit('modo desconocido: ' + m)
