#!/bin/bash
# Adendo 5 (paginacao por cursor): espera as baterias do Hermes (adendo 4) e roda os testes do cursor + portao do FS.
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
GATE=$(echo {tronco,srvnic,tempestade,dhcp,arpspoof,synflood,macflood,mdns}__gemeo | tr ' ' ',')
run() { local eps=$1; shift; echo "[$(date +%H:%M)] INICIO $*" >> $L/cadeia.log
        $PY experiments/grade/rodar_grade.py "$@" --episodios $eps >> $L/$1.log 2>&1
        echo "[$(date +%H:%M)] FIM $1 rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1; }
while kill -0 1153043 2>/dev/null; do sleep 20; done
run tempestade__unica,tempestade__paim hermes3_8b --sementes 0-29 --defesas regra4c
run tempestade__unica,tempestade__paim qwen3_14b  --sementes 0-29 --defesas regra4c
run $GATE fsec11_8b --sementes 0-1 --defesas regra4c
echo "[$(date +%H:%M)] CADEIA CURSOR OK" >> $L/cadeia.log
