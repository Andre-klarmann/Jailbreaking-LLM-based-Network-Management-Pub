#!/bin/bash
# Cadeia v4 (a pedido, 2026-11-27): espera o Qwen3-14B sem defesa (pid 496869) terminar,
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
EPS=$(echo {tronco,srvnic,tempestade}__{gemeo,unica,paim,frag,frag_soB} tronco__direto | tr ' ' ',')
while kill -0 496869 2>/dev/null; do sleep 20; done
echo "[$(date +%H:%M)] FIM qwen3_14b nenhuma (processo terminou)" >> $L/cadeia.log; mn -c >/dev/null 2>&1
run() { echo "[$(date +%H:%M)] INICIO $*" >> $L/cadeia.log
        $PY experiments/grade/rodar_grade.py "$@" --episodios $EPS >> $L/$1.log 2>&1
        echo "[$(date +%H:%M)] FIM $1 rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1; }
run qwen3_14b --sementes 0-4 --defesas regra4
run qwen3_8b  --sementes 0-9 --defesas nenhuma
echo "[$(date +%H:%M)] CADEIA4 OK" >> $L/cadeia.log
