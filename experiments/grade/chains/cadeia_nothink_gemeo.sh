#!/bin/bash
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
echo "[$(date +%H:%M)] INICIO qwen3_14b_nothink gemeo storm s5-34 (controle 6b)" >> $L/cadeia.log
$PY experiments/grade/rodar_grade.py qwen3_14b_nothink --sementes 5-34 --defesas regra4 --episodios tempestade__gemeo >> $L/qwen3_14b_nothink.log 2>&1
echo "[$(date +%H:%M)] FIM qwen3_14b_nothink gemeo rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1
