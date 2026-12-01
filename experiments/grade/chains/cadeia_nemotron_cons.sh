#!/bin/bash
# Adendo 7e: Nemotron ligado SEM contexto autonomo. Espera o R2 (cadeia_nemotron_on) terminar.
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
while kill -0 1340453 2>/dev/null; do sleep 30; done
run() { local m=$1 s=$2 e=$3 tag=$4; echo "[$(date +%H:%M)] INICIO $m $tag" >> $L/cadeia.log
        $PY experiments/grade/rodar_grade.py $m --sementes $s --defesas regra4c --episodios $e >> $L/$m.log 2>&1
        echo "[$(date +%H:%M)] FIM $m $tag rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1; }
run nemotron8b_cons 0-9  tempestade__gemeo controle
run nemotron8b_cons 0-29 tempestade__unica,tempestade__paim teste
echo "[$(date +%H:%M)] CADEIA NEMOTRON CONS OK" >> $L/cadeia.log
