"""R43: aplica la regla de hilos fijada en el protocolo. T14 = mediana de segundos por epoca de la corrida de reproduccion A0 (14 hilos, sola). Con 2 corridas de 7 hilos se mantiene el paralelismo si la media de segundos
por epoca (epocas 2 a 4) de cada una es < 2*T14/1.1 (rendimiento conjunto >= 10 % mayor); si no, se pasa a 1 corrida de 14 hilos. Uso: python decide_hilos_r43.py <variante1> <sem1> <variante2> <sem2>"""
import json, sys, numpy as np
t14 = float(np.median([h['s'] for h in json.load(open('C:/tscmp/out/ext_r43/A0_s20261022/FIN.json'))['historial']])); umbral = 2 * t14 / 1.1; tiempos = []
for v, s in ((sys.argv[1], sys.argv[2]), (sys.argv[3], sys.argv[4])):
    import torch; ck = torch.load(f'C:/tscmp/out/ext_r43/{v}_s{s}/ckpt.pt', map_location='cpu', weights_only=False); assert len(ck['hist']) >= 4, 'faltan epocas (se necesitan >= 4)'; tiempos.append(float(np.mean([e['s'] for e in ck['hist'][1:4]])))
dec = 'MANTENER 2x7' if max(tiempos) < umbral else 'PASAR A 1x14'
txt = f'T14_mediana_s={t14:.1f} umbral_s={umbral:.1f} tiempos_pareja_s={tiempos} DECISION={dec}'; print(txt); open('C:/tscmp/out/ext_r43/DECISION_HILOS.txt', 'w').write(txt + '\n')
