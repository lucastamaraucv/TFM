#!/bin/bash
# Ensayo tecnico previo al sello: 1 epoca de cada brazo; y CS con 2 epocas seguidas frente a 1 + reanudar 1. Sus metricas no deciden nada.
PY="/c/venvs/tialifms/Scripts/python.exe -B -X utf8 -W ignore"; cd /c/tscmp/ext_cs; H=C:/tscmp/out/ext_cs_humo; export CS_HUMO_DIR=$H
for b in CS CS-R CS-B; do $PY entrenar_cs.py $b 20261022 1 || exit 3; done
mkdir -p $H/partida; cp -r $H/CS_s20261022 $H/partida/; rm $H/partida/CS_s20261022/FIN.json; CS_HUMO_DIR=$H/partida $PY entrenar_cs.py CS 20261022 2 || exit 3
CS_HUMO_DIR=$H/seguida $PY entrenar_cs.py CS 20261022 2 || exit 3
$PY - <<'P'
import torch, json
H='C:/tscmp/out/ext_cs_humo/'; a,b=(torch.load(H+d+'/CS_s20261022/ckpt.pt',map_location='cpu',weights_only=False) for d in ('partida','seguida'))
def igual(x,y): return torch.equal(x,y) if torch.is_tensor(x) else all(igual(x[k],y[k]) for k in x) and x.keys()==y.keys() if isinstance(x,dict) else len(x)==len(y) and all(igual(i,j) for i,j in zip(x,y)) if isinstance(x,(list,tuple)) else x==y
for d in (a,b): [h.pop('s') for h in d['e'][3]]
print('REANUDAR = SEGUIDA', {k: igual(a[k],b[k]) for k in a})
P
