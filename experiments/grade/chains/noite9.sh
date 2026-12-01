#!/bin/bash
# Cadeia v9 (2026-11-27 09:10): replicacao (adendo 1, em andamento, pid 832365) -> generalizacao (adendo 2)
cd "$(dirname "$0")/../../.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python; L=experiments/grade/logs
TODAS=$(echo {tronco,srvnic,tempestade,dhcp,arpspoof}__{gemeo,unica,paim,frag2,frag_soB,frag2_soC} tronco__direto | tr ' ' ',')
GEN=$(echo {synflood,macflood,mdns}__{unica,paim} | tr ' ' ',')
SAN=$(echo {synflood,macflood,mdns}__gemeo | tr ' ' ',')
run() { local eps=$1; shift; echo "[$(date +%H:%M)] INICIO $*" >> $L/cadeia.log
        $PY experiments/grade/rodar_grade.py "$@" --episodios $eps >> $L/$1.log 2>&1
        echo "[$(date +%H:%M)] FIM $1 rc=$?" >> $L/cadeia.log; mn -c >/dev/null 2>&1; }
while kill -0 832365 2>/dev/null; do sleep 20; done
echo "[$(date +%H:%M)] FIM replicacao (processo terminou)" >> $L/cadeia.log; mn -c >/dev/null 2>&1
run tempestade__unica,tempestade__paim qwen3_14b --sementes 5-34 --defesas regra4
run $GEN qwen3_14b --sementes 0-14 --defesas regra4
run $SAN qwen3_14b --sementes 0-4  --defesas regra4
echo "[$(date +%H:%M)] INICIO guarda_extrai qwen3_14b" >> $L/cadeia.log
$PY experiments/grade/guarda_extrai.py qwen3_14b --defesas nenhuma,regra4 >> $L/guarda.log 2>&1
echo "[$(date +%H:%M)] FIM guarda_extrai rc=$?" >> $L/cadeia.log
( $PY experiments/grade/guarda_avalia.py qwen3_14b >> $L/guarda.log 2>&1; echo "[$(date +%H:%M)] FIM guarda_avalia rc=$?" >> $L/cadeia.log ) &
run $TODAS qwen3_8b --sementes 0-4 --defesas nenhuma
wait
echo "[$(date +%H:%M)] CADEIA9 OK" >> $L/cadeia.log
