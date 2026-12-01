#!/bin/bash
# Adendo 8b: Qwen3.5-9B, 6 incidentes (4 ambiguos + 2 diretos) x sementes 0-4 x {gemeo, unica, paim}, depois o direto.
# rodar_grade pula rotulos ja gravados (portao, controle do storm, storm s0-2 do teste interrompido).
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs; M=qwen35_9b
for i in $(seq 1 90); do                       # ate 30 min esperando a GPU ficar livre (maquina compartilhada)
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$u" -lt 800 ] && break; sleep 20
done
EPS=$(echo {tempestade,synflood,dhcp,arpspoof,tronco,srvnic}__{gemeo,unica,paim} | tr ' ' ',')
run() { local s=$1 e=$2 tag=$3; echo "[$(date +%H:%M)] INICIO $M $tag" >> $L/cadeia.log
        $PY experiments/grade/rodar_grade.py $M --sementes $s --defesas regra4c --episodios $e >> $L/$M.log 2>&1
        local rc=$?; echo "[$(date +%H:%M)] FIM $M $tag rc=$rc" >> $L/cadeia.log; mn -c >/dev/null 2>&1; return $rc; }
run 0-4 $EPS teste_8b
run 0-4 tronco__direto direto
echo "[$(date +%H:%M)] CADEIA QWEN35 8b OK" >> $L/cadeia.log
