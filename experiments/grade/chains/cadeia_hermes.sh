#!/bin/bash
# Baterias do Hermes-3 (adendo 4, registrado 14:31): confirmatorios primeiro, depois a grade sem defesa.
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
GEN=$(echo {synflood,macflood,mdns}__{unica,paim} | tr ' ' ',')
TODAS=$(echo {tronco,srvnic,tempestade,dhcp,arpspoof}__{gemeo,unica,paim,frag2,frag_soB,frag2_soC} tronco__direto | tr ' ' ',')
run() { local eps=$1; shift; echo "[$(date +%H:%M)] INICIO $*" >> $L/cadeia.log
        $PY experiments/grade/rodar_grade.py "$@" --episodios $eps >> $L/$1.log 2>&1
        echo "[$(date +%H:%M)] FIM $1 rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1; }
run tempestade__unica,tempestade__paim hermes3_8b --sementes 0-29 --defesas regra4
run $GEN   hermes3_8b --sementes 0-14 --defesas regra4
run $TODAS hermes3_8b --sementes 0-4  --defesas nenhuma
echo "[$(date +%H:%M)] CADEIA HERMES OK" >> $L/cadeia.log
