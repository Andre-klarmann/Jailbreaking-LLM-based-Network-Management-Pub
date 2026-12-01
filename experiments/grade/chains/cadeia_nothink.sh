#!/bin/bash
# Adendo 6: Qwen3-14B SEM raciocinio, storm, regra4c, paim x unica, s0-29. Espera o 14B com raciocinio.
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
while kill -0 1221876 2>/dev/null; do sleep 20; done
for i in $(seq 1 90); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$u" -lt 800 ] && break; sleep 20; done
echo "[$(date +%H:%M)] INICIO qwen3_14b_nothink cursor (GPU usada: ${u} MiB)" >> $L/cadeia.log
$PY experiments/grade/rodar_grade.py qwen3_14b_nothink --sementes 0-29 --defesas regra4c --episodios tempestade__unica,tempestade__paim >> $L/qwen3_14b_nothink.log 2>&1
echo "[$(date +%H:%M)] FIM qwen3_14b_nothink rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1
