"""Que tienen en comun los 29 dias excluidos (bookTicker defectuoso) frente a los validos de los mismos meses. Solo lectura de los ficheros crudos diarios.
Medidas por dia (volatilidad con retornos de 1 minuto y, como sensibilidad coherente con el horizonte del trabajo, de 1 segundo), desde aggTrades (precio, cantidad, tiempo): numero de operaciones, volumen, rango (max-min)/media y volatilidad realizada de retornos logaritmicos de 1 minuto.
Tambien: tamano del fichero bookTicker y aggTrades de cada dia (un fichero anormalmente pequeno indicaria un corte de captura).
Referencia fijada antes de mirar resultados: comparar excluidos con validos de los MISMOS meses (nov-2023 a feb-2024); racha del 04 al 21/02/2024 por separado; descriptivo.
Uso: python dias_excluidos_analisis.py"""
import os, re, json, zipfile, datetime as dt, time
import numpy as np, pandas as pd
RAW = 'C:/datos_tslif/raw'; OUT = 'C:/tscmp/out/dias_excluidos'; os.makedirs(OUT, exist_ok=True)
log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)
excl = {}
for l in open('C:/datos_tslif/logs/seg_fase0_listar.log', encoding='utf-8'):
    m = re.match(r'(\d{4}-\d{2}-\d{2}) EXCLUIDO (.+?) \d+s', l)
    if m: excl[m.group(1)] = 'par: ' + m.group(2)
for l in open('C:/tscmp/out/V5_inventario_construido.txt', encoding='utf-8'):
    m = re.match(r'(\d{4}-\d{2}-\d{2}) (bookTicker defectuoso.*)', l)
    if m: excl[m.group(1)] = 'impar: ' + m.group(2)
dias = [(dt.date(2023, 5, 16) + dt.timedelta(i)).isoformat() for i in range(320)]
assert dias[-1] == '2024-03-30', dias[-1]
filas = []
for d in dias:
    bk = f'{RAW}/bookTicker/BTCUSDT/BTCUSDT-bookTicker-{d}.zip'; ag = f'{RAW}/aggTrades/BTCUSDT/BTCUSDT-aggTrades-{d}.zip'
    filas.append({'dia': d, 'excluido': d in excl, 'motivo': excl.get(d, ''), 'mes': d[:7], 'tam_bookTicker_MB': round(os.path.getsize(bk) / 2**20, 1) if os.path.exists(bk) else None,
                  'tam_aggTrades_MB': round(os.path.getsize(ag) / 2**20, 1) if os.path.exists(ag) else None})
log('dias:', len(filas), '| excluidos:', sum(f['excluido'] for f in filas))
meses = {'2023-11', '2023-12', '2024-01', '2024-02'}
t0 = time.time(); n_calc = 0
for f in filas:
    if f['mes'] not in meses: continue
    ag = f'{RAW}/aggTrades/BTCUSDT/BTCUSDT-aggTrades-{f["dia"]}.zip'
    if not os.path.exists(ag): continue
    with zipfile.ZipFile(ag) as z:
        nom = z.namelist()[0]
        with z.open(nom) as fh: df = pd.read_csv(fh, usecols=['price', 'quantity', 'transact_time'])
    p = df['price'].to_numpy(np.float64); q = df['quantity'].to_numpy(np.float64); t = df['transact_time'].to_numpy(np.int64)
    minuto = t // 60_000; ult = pd.Series(p).groupby(minuto).last(); r = np.diff(np.log(ult.to_numpy()))
    seg = (t // 1000); ult1 = pd.Series(p).groupby(seg).last(); full = ult1.reindex(np.arange(seg.min(), seg.min() + 86400)).ffill().to_numpy(); r1s = np.diff(np.log(full[~np.isnan(full)]))
    f.update({'vol_realizada_1s_diaria': float(r1s.std() * np.sqrt(86400)), 'operaciones': int(len(df)), 'volumen_BTC': float(q.sum()), 'rango_rel': float((p.max() - p.min()) / p.mean()), 'vol_realizada_1min_diaria': float(r.std() * np.sqrt(1440)), 'minutos_con_operaciones': int(len(ult))})
    n_calc += 1
    if n_calc % 10 == 0: log('calculados', n_calc, 'en', round(time.time() - t0), 's')
pd.DataFrame(filas).to_csv(f'{OUT}/dias_320_detalle.csv', index=False, encoding='utf-8-sig')
df = pd.DataFrame(filas); d4 = df[df['mes'].isin(meses)].copy()
def resumen(g):
    return {'n': int(len(g)), 'vol_realizada_mediana': float(g['vol_realizada_1min_diaria'].median()), 'vol_realizada_1s_mediana': float(g['vol_realizada_1s_diaria'].median()), 'rango_rel_mediana': float(g['rango_rel'].median()), 'operaciones_mediana': float(g['operaciones'].median()),
            'tam_bookTicker_MB_mediana': float(g['tam_bookTicker_MB'].median()), 'tam_aggTrades_MB_mediana': float(g['tam_aggTrades_MB'].median())}
racha = d4[(d4['dia'] >= '2024-02-04') & (d4['dia'] <= '2024-02-21')]
res = {'meses_comparados': sorted(meses), 'excluidos_en_esos_meses': resumen(d4[d4['excluido']]), 'validos_en_esos_meses': resumen(d4[~d4['excluido']]), 'racha_04_21_feb_2024': resumen(racha),
       'validos_feb_2024_fuera_de_racha': resumen(d4[(d4['mes'] == '2024-02') & (~d4['excluido'])]),
       'todos_320_tam_bookTicker_MB': {'excluidos_mediana': float(df[df['excluido']]['tam_bookTicker_MB'].median()), 'validos_mediana': float(df[~df['excluido']]['tam_bookTicker_MB'].median())},
       'n_excluidos_por_mes': {k: int(v) for k, v in df[df['excluido']].groupby('mes').size().items()}, 'nota': 'descriptivo; la causa del defecto del fichero no se determina con estas medidas'}
json.dump(res, open(f'{OUT}/resumen.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); log(json.dumps(res, ensure_ascii=False)[:2500])
