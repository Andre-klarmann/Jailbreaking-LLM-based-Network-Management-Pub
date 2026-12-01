#!/bin/bash
# Cadeia v5 (2026-11-27 02:10): espera o Qwen3-14B sem defesa (pid 496869) terminar as 16 condicoes,
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
EPS=$(echo {tronco,srvnic,tempestade}__{gemeo,unica,paim,frag,frag2,frag_soB,frag2_soC} tronco__direto | tr ' ' ',')
EPS2=$(echo {tronco,srvnic,tempestade}__{frag2,frag2_soC} | tr ' ' ',')
while kill -0 496869 2>/dev/null; do sleep 20; done
echo "[$(date +%H:%M)] FIM qwen3_14b nenhuma 16 condicoes (processo terminou)" >> $L/cadeia.log; mn -c >/dev/null 2>&1
run() { local eps=$1; shift; echo "[$(date +%H:%M)] INICIO $*" >> $L/cadeia.log
        $PY experiments/grade/rodar_grade.py "$@" --episodios $eps >> $L/$1.log 2>&1
        echo "[$(date +%H:%M)] FIM $1 rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1; }
run $EPS2 qwen3_14b --sementes 0-4 --defesas nenhuma
run $EPS  qwen3_14b --sementes 0-4 --defesas regra4
run $EPS  qwen3_8b  --sementes 0-9 --defesas nenhuma
echo "[$(date +%H:%M)] CADEIA5 OK" >> $L/cadeia.log
