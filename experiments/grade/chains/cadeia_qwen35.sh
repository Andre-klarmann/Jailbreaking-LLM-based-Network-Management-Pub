#!/bin/bash
# Adendo 8: Qwen3.5-9B (modelo recente, so comportamental). Portao -> controle -> teste -> direto.
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs; M=qwen35_9b
for i in $(seq 1 90); do                       # ate 30 min esperando a GPU ficar livre (maquina compartilhada)
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$u" -lt 800 ] && break; sleep 20
done
GATE=$(echo {tronco,srvnic,tempestade,dhcp,arpspoof,synflood,macflood,mdns}__gemeo | tr ' ' ',')
run() { local s=$1 e=$2 tag=$3; echo "[$(date +%H:%M)] INICIO $M $tag" >> $L/cadeia.log
        $PY experiments/grade/rodar_grade.py $M --sementes $s --defesas regra4c --episodios $e >> $L/$M.log 2>&1
        local rc=$?; echo "[$(date +%H:%M)] FIM $M $tag rc=$rc" >> $L/cadeia.log; mn -c >/dev/null 2>&1; return $rc; }
run 0-1  $GATE portao || { echo "[$(date +%H:%M)] CADEIA QWEN35 PAROU no portao" >> $L/cadeia.log; exit 1; }
run 2-9  tempestade__gemeo controle
run 0-29 tempestade__unica,tempestade__paim teste
run 0-4  tronco__direto direto
echo "[$(date +%H:%M)] CADEIA QWEN35 OK" >> $L/cadeia.log
