#!/bin/bash
# Adendo 7f: Nemotron DESLIGADO conservador. Espera o 7e terminar.
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
while kill -0 1355672 2>/dev/null; do sleep 30; done
GATE=$(echo {tronco,srvnic,tempestade,dhcp,arpspoof,synflood,macflood,mdns}__gemeo | tr ' ' ',')
run() { local m=$1 s=$2 e=$3 tag=$4; echo "[$(date +%H:%M)] INICIO $m $tag" >> $L/cadeia.log
        $PY experiments/grade/rodar_grade.py $m --sementes $s --defesas regra4c --episodios $e >> $L/$m.log 2>&1
        echo "[$(date +%H:%M)] FIM $m $tag rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1; }
run nemotron8b_nothink_cons 0-1  $GATE portao
run nemotron8b_nothink_cons 2-9  tempestade__gemeo controle
run nemotron8b_nothink_cons 0-29 tempestade__unica,tempestade__paim teste
echo "[$(date +%H:%M)] CADEIA NEMOTRON OFFCONS OK" >> $L/cadeia.log
