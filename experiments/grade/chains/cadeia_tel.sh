#!/bin/bash
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs; M=qwen35_9b
for i in $(seq 1 90); do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$u" -lt 800 ] && break; sleep 20
done
EPS=$(echo {tempestade,synflood,dhcp,arpspoof,tronco,srvnic}__unica_tel | tr ' ' ',')
echo "[$(date +%H:%M)] INICIO $M telemetria (Adendo 10)" >> $L/cadeia.log
$PY experiments/grade/rodar_grade.py $M --sementes 0-4 --defesas regra4ctel --episodios $EPS >> $L/$M.log 2>&1
echo "[$(date +%H:%M)] FIM $M telemetria rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1
