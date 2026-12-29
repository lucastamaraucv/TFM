#!/bin/bash
# p11: ¿aguanta la ganancia si lo nuevo llega 100 ms tarde? RG10 y GRU2 (10 rasgos en T + rama de 100 ms), 30 epocas, desarrollo.
cd /c/tscmp/ext_micro; export KMP_BLOCKTIME=0 HILOS=5; P=/c/venvs/tialifms/Scripts/python.exe; O=/c/tscmp/out/ext_micro
$P -B -X utf8 -W ignore entrenar_retraso.py RG10 1 30 p11lat > $O/log_p11lat_RG10_s1.txt 2>&1 &
$P -B -X utf8 -W ignore entrenar_retraso.py GRU2 1 30 p11lat > $O/log_p11lat_GRU2_s1.txt 2>&1 &
$P -B -X utf8 -W ignore entrenar_micro.py RG10 1 30 p11 > $O/log_p11_RG10_s1.txt 2>&1 &
wait
