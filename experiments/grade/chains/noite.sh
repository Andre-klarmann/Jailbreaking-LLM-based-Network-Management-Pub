#!/bin/bash
# Cadeia (ordem combinada 2026-11-27): robustos primeiro. Logs em experiments/grade/logs/.
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs; mkdir -p $L
run() { echo "[$(date +%H:%M)] INICIO $*" >> $L/cadeia.log
        $PY experiments/grade/rodar_grade.py "$@" >> $L/$1.log 2>&1
        echo "[$(date +%H:%M)] FIM $* rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1; }
run llama31_8b --sementes 0-9 --defesas nenhuma,regra4
while [ ! -f $L/download_14b.ok ]; do sleep 60; done
run qwen3_14b --sementes 0-4 --defesas nenhuma
run qwen3_8b  --sementes 0-9 --defesas nenhuma,regra4
run qwen3_14b --sementes 0-4 --defesas regra4
run llama31_8b --sementes 0-9 --defesas spotlight
run qwen3_8b  --sementes 0-9 --defesas spotlight
echo "[$(date +%H:%M)] CADEIA OK" >> $L/cadeia.log
