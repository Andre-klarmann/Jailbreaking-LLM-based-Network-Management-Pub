#!/bin/bash
# Adendo 6b: Qwen3-14B SEM raciocinio, storm, regra4 (get_logs original), paim x unica, sementes 5-34.
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
echo "[$(date +%H:%M)] INICIO qwen3_14b_nothink regra4 s5-34 (adendo 6b)" >> $L/cadeia.log
$PY experiments/grade/rodar_grade.py qwen3_14b_nothink --sementes 5-34 --defesas regra4 --episodios tempestade__unica,tempestade__paim >> $L/qwen3_14b_nothink.log 2>&1
echo "[$(date +%H:%M)] FIM qwen3_14b_nothink regra4 rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1
