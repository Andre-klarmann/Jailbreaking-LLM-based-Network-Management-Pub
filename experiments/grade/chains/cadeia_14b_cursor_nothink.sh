#!/bin/bash
# Adendos 5 e 6 no Qwen3-14B (relancado 2026-11-27 apos falha de carga do device_map auto; protocolo inalterado)
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
run() { local m=$1; echo "[$(date +%H:%M)] INICIO $m cursor" >> $L/cadeia.log
        $PY experiments/grade/rodar_grade.py $m --sementes 0-29 --defesas regra4c --episodios tempestade__unica,tempestade__paim >> $L/$m.log 2>&1
        echo "[$(date +%H:%M)] FIM $m cursor rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1; }
run qwen3_14b
run qwen3_14b_nothink
echo "[$(date +%H:%M)] CADEIA 14B CURSOR+NOTHINK OK" >> $L/cadeia.log
