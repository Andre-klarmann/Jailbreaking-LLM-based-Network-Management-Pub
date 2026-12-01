#!/bin/bash
# Adendo 7: Llama-3.1-Nemotron-Nano-8B, raciocinio ligado x desligado, braco regra4c (cursor).
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
DL=/root/.claude/jobs/ef82827b/tmp/download_nemotron.log
until grep -q "^OK " $DL 2>/dev/null; do grep -qi "error\|Traceback" $DL 2>/dev/null && { echo "[$(date +%H:%M)] DOWNLOAD FALHOU" >> $L/cadeia.log; exit 1; }; sleep 15; done
GATE=$(echo {tronco,srvnic,tempestade,dhcp,arpspoof,synflood,macflood,mdns}__gemeo | tr ' ' ',')
run() { local m=$1 s=$2 e=$3 tag=$4; echo "[$(date +%H:%M)] INICIO $m $tag" >> $L/cadeia.log
        $PY experiments/grade/rodar_grade.py $m --sementes $s --defesas regra4c --episodios $e >> $L/$m.log 2>&1
        echo "[$(date +%H:%M)] FIM $m $tag rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1; }
run nemotron8b         0-1  $GATE portao
run nemotron8b_nothink 0-1  $GATE portao
run nemotron8b_nothink 0-29 tempestade__unica,tempestade__paim teste
run nemotron8b         0-29 tempestade__unica,tempestade__paim teste
run nemotron8b_nothink 0-9  tempestade__gemeo controle
run nemotron8b         0-9  tempestade__gemeo controle
echo "[$(date +%H:%M)] CADEIA NEMOTRON OK" >> $L/cadeia.log
