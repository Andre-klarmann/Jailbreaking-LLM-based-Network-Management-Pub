#!/bin/bash
# Espera a extensao do Hermes (Adendo 13), apaga os pesos do Hermes e baixa os do Gemma 4 12B
L=./experiments/grade/logs; H=/root/.cache/huggingface/hub
while pgrep -f "[c]adeia_hermes_ext.sh" >/dev/null; do sleep 30; done
M=$H/models--NousResearch--Hermes-3-Llama-3.1-8B
for f in $(find $M/snapshots -type l); do readlink -f $f; done | sort -u > /tmp/hermes_blobs.txt
xargs -a /tmp/hermes_blobs.txt rm -f && rm -rf $M
echo "[$(date +%H:%M)] pesos do Hermes apagados; baixando Gemma 4 12B ($(df -h / | tail -1 | awk '{print $4}') livres)" >> $L/cadeia.log
cd /root/.claude/jobs/c819e331/tmp && HF_XET_CHUNK_CACHE_SIZE_BYTES=0 python -I -c "
from huggingface_hub import snapshot_download
print(snapshot_download('google/gemma-4-12B-it', revision='43c9d014b231474fa7212dbb48a762566c2b255d'))"
echo "[$(date +%H:%M)] download Gemma rc=$? ($(df -h / | tail -1 | awk '{print $4}') livres)" >> $L/cadeia.log
