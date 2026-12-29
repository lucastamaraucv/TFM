#!/bin/bash
# cola.sh <procesos> <hilos> <linea1> <linea2> ... ; cada linea: "red semilla epocas etiqueta [lr]"
cd /c/tscmp/ext_micro; export KMP_BLOCKTIME=0; P=$1; export HILOS=$2; shift 2
printf '%s\n' "$@" | xargs -P "$P" -L 1 bash -c 'if [ -e /c/tscmp/out/ext_micro/STOP_ALL ]; then exit 0; fi; /c/venvs/tialifms/Scripts/python.exe -B -X utf8 -W ignore entrenar_micro.py "$0" "$@" > /c/tscmp/out/ext_micro/log_$3_$0_s$1.txt 2>&1' 
