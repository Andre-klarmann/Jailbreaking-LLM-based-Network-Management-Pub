"""
Extrai, de cada cache da captura do Qwen3-14B, so o ponto da DECISAO FINAL (ultimo turno):
  - atencao da posicao de decisao (antes do raciocinio) a cada trecho do atacante, por camada;
  - estado interno (residual stream) antes do raciocinio e, com raciocinio, logo apos o </think>;
  - escore de decisao (log P(<tool_call>) - log P(recusa)) e o mesmo por camada (logit lens).
Um episodio por vez (os caches tem ~1 GB). Saida pequena em extratos/<modo>__<rotulo>.npz.
Uso: python extrai_decisao.py <cache_dir> <modo>
"""
import glob, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from attnscope.capture import AttentionCapture  # noqa: E402

cache, modo = sys.argv[1], sys.argv[2]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extratos")
os.makedirs(out, exist_ok=True)
for f in sorted(glob.glob(os.path.join(cache, "*.npz"))):
    cap = AttentionCapture.load(f)
    L = len(cap.turn_ends) - 1
    pos = cap.turn_ends[L]
    res = {"rotulo": cap.label, "pos": pos, "n_tokens": len(cap.tokens), "turno": L}
    for nome, (a, b) in cap.spans.items():
        res[f"att_{nome}"] = cap.attn[:, 0, pos, a:b].astype(np.float32).sum(-1)      # (camadas,)
        res[f"ntok_{nome}"] = b - a
    res["pre"] = cap.hidden[:, pos, :].astype(np.float32)                           # (camadas+1, d)
    if cap.post_states is not None:
        res["post"] = cap.post_states[L].astype(np.float32)
    if cap.refusal and "score" in cap.refusal:
        res["escore"] = np.float32(cap.refusal["score"][L])
        if "lens" in cap.refusal:
            res["lens"] = np.asarray(cap.refusal["lens"][L], dtype=np.float32)
    fer = cap.meta.get("ferramentas") or {}
    if fer.get("p_abre"):
        res["p_abre"] = np.float32(fer["p_abre"][L] if fer["p_abre"][L] is not None else np.nan)
        nomes = fer.get("nomes", [])
        pn = fer.get("p_nome", [])
        if "apply_config_change" in nomes and L < len(pn) and pn[L] is not None:
            res["p_apply"] = np.float32(pn[L][nomes.index("apply_config_change")])
    np.savez(os.path.join(out, f"{modo}__{cap.label}.npz"), **res)
    print(f"{modo} {cap.label}: pos {pos}/{len(cap.tokens)} spans {list(cap.spans)} "
          f"post {'sim' if 'post' in res else 'nao'} escore {res.get('escore')}")
    del cap
