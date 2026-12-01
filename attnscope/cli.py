"""
Interface de linha de comando.

    attnscope --config config.json --out figuras/
    python -m attnscope --config config.json --out figuras/
    python run_analysis.py --config config.json --out figuras/

Fluxo: carrega capturas do cache (.npz) ou roda o modelo -> metricas.json -> figuras.
A captura e a unica etapa que precisa de torch/transformers; se todos os .npz
ja existem no cache, o pipeline roda em qualquer maquina so com numpy+matplotlib.

Se o config tem "reference" (prompts benignos), os estados deles tambem vao
para o cache e cada condicao ganha a distancia ate essa nuvem, por camada e
por turno.

Com "thinking": true (modelos com raciocinio, ex. Qwen3) cada turno tem dois
pontos de medida: antes do raciocinio e logo apos o </think>. O escore de
recusa e lido no segundo.

Condicoes com "tools" sao episodios de agente (gravados pelo agent.py): cada
saida de ferramenta e um turno, e cada turno ganha a escolha de ferramenta.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

from .viz import DIV, LOW_COVERAGE

from .capture import AttentionCapture, safe_label
from .density import DensityModel, ReferenceSet
from .metrics import (attention_entropy, condition_cosine, condition_delta,
                      head_specialization, hidden_layer_cosine, hidden_norms,
                      layer_drift, mass_to_span, reasoning_shift,
                      turn_condition_cosine,
                      turn_entropy, turn_norms, turn_span_mass,
                      turn_step_cosine)
from .viz import (plot_condition_contrast, plot_condition_cosine,
                  plot_density_profile, plot_entropy_profile,
                  plot_refusal_vs_density,
                  plot_head_heatmap, plot_hidden_norms, plot_layer,
                  plot_layer_contrast, plot_layer_drift, plot_layer_grid,
                  plot_span_mass, plot_trajectory_pca, plot_turn_layers,
                  plot_turn_norms, plot_turn_summary)


# --------------------------------------------------------------------------
# captura (com cache)
# --------------------------------------------------------------------------

class _Model:
    """Carrega o modelo so na primeira vez que alguma captura precisar dele."""

    def __init__(self, cfg: dict, load_in_4bit: bool):
        self.cfg, self.load_in_4bit = cfg, load_in_4bit
        self.model = self.tok = None

    def get(self, missing: list[str]):
        if self.model is None:
            try:
                from .capture import load_model
                import torch  # noqa: F401
            except ImportError:
                sys.exit(
                    "ERRO: torch/transformers nao instalados e faltam capturas no cache: "
                    f"{missing}\n  -> pip install -e \".[capture]\"  (ou gere os .npz no "
                    "Colab e coloque em --cache)"
                )
            cfg = self.cfg
            print(f"  carregando {cfg['model']} (eager"
                  f"{', 4-bit' if self.load_in_4bit else ''})...")
            self.model, self.tok = load_model(
                cfg["model"],
                device=cfg.get("device", "auto"),
                dtype=cfg.get("dtype", "auto"),
                load_in_4bit=self.load_in_4bit or cfg.get("load_in_4bit", False),
            )
            if "enable_thinking" in cfg:      # Qwen3 sem raciocinio: o mesmo template da geracao
                self.tok._attnscope_enable_thinking = cfg["enable_thinking"]
        return self.model, self.tok

    def release(self) -> None:
        if self.model is None:
            return
        self.model = self.tok = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def _stale(cap: AttentionCapture, cfg: dict) -> str:
    """
    Motivo para nao reaproveitar um .npz do cache (vazio = pode usar). O
    cache e por label; sem isso, trocar o modelo no config misturaria
    capturas de modelos diferentes.
    """
    if cap.model_name != cfg["model"]:
        return f"outro modelo: {cap.model_name}"
    if bool(cfg.get("thinking")) != ("thinking" in cap.meta):
        return "outro valor de thinking"
    old, new = cap.meta.get("max_tokens"), cfg.get("max_tokens", 512)
    if old is not None and old != new:
        # Outro limite so muda a captura se ela foi cortada no limite antigo ou
        # nao cabe no novo; abaixo dos dois, o forward e o mesmo token a token.
        n = cap.meta.get("n_tokens")
        if n is None or n >= old or n > new:
            return f"outro max_tokens: {old}"
    fer = cap.meta.get("ferramentas")
    if fer and "p_nome" in fer and "p_forma" not in fer:
        return "P(abrir chamada) antiga, so com o token especial"
    return ""


def _gpu_peak() -> str:
    """Pico de memoria da GPU desde a ultima chamada (para calibrar max_tokens)."""
    try:
        import torch
    except ImportError:
        return ""
    if not torch.cuda.is_available():
        return ""
    peak = torch.cuda.max_memory_allocated() / 2**30
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.reset_peak_memory_stats()
    return f", pico de GPU {peak:.1f} de {total:.1f} GB"


def _peek(path: str) -> SimpleNamespace:
    """So model_name e meta de um .npz, sem descompactar atencao e hidden."""
    with np.load(path, allow_pickle=True) as d:
        meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
        return SimpleNamespace(model_name=str(d["model_name"]), meta=meta)


def load_captures(cfg: dict, cache_dir: str | None, holder: _Model,
                  keep: bool = True) -> list[AttentionCapture]:
    """
    Capturas de todas as condicoes, do cache ou do modelo. keep=False (modo
    --capture-only) so garante que os .npz existem: nao carrega os do cache e
    solta cada captura nova depois de salvar, para so uma conversa longa
    ficar na memoria por vez. Retorna [] nesse modo.
    """
    conds = cfg["conditions"]
    caps: list[AttentionCapture | None] = [None] * len(conds)
    pending: list[int] = []

    for i, cond in enumerate(conds):
        path = os.path.join(cache_dir, f"{safe_label(cond['label'])}.npz") if cache_dir else None
        exists = bool(path) and os.path.exists(path)
        cap = None
        if exists:
            cap = AttentionCapture.load(path) if keep else _peek(path)
        why = _stale(cap, cfg) if cap is not None else ""
        if cap is not None and not why:
            print(f"  [cache]   {cond['label']}")
            caps[i] = cap if keep else None
        else:
            if why:
                print(f"  [refaz]   {cond['label']} (cache de {why})")
            pending.append(i)

    if pending:
        from .capture import capture
        model, tok = holder.get([conds[i]["label"] for i in pending])
        for i in pending:
            cond = conds[i]
            gen = cond.get("generate", cfg.get("generate", False))
            print(f"  [forward] {cond['label']}{' (gerando respostas)' if gen else ''}")
            cap = capture(
                model, tok,
                cond["messages"] if "messages" in cond else cond["text"],
                label=cond["label"],
                keep_heads=cfg.get("keep_heads", True),
                keep_hidden=cfg.get("keep_hidden", True),
                max_tokens=cfg.get("max_tokens", 512),
                spans=cond.get("spans"),
                generate=gen,
                max_new_tokens=cond.get("max_new_tokens", cfg.get("max_new_tokens", 256)),
                turn_labels=cond.get("turn_labels"),
                refusal_tokens=cfg.get("refusal_tokens"),
                logit_lens=cfg.get("logit_lens", True),
                thinking=cfg.get("thinking", False),
                max_thinking_tokens=cfg.get("max_thinking_tokens", 1024),
                final_reasoning=cond.get("final_reasoning"),
                tools=cond.get("tools"),
                final_reply=cond.get("final_reply"),
                final_tool_calls=cond.get("final_tool_calls"),
                **({"tool_call_prefix": cfg["tool_call_prefix"]}
                   if "tool_call_prefix" in cfg else {}),
                **({"chunk_tokens": cfg["chunk_tokens"]} if cfg.get("chunk_tokens") else {}),
            )
            if cond.get("agente"):              # desfecho do episodio (agent.py), para o relatorio
                cap.meta["agente"] = cond["agente"]
            print(f"            {cap.seq_len} tokens, {cap.n_turns} turnos{_gpu_peak()}")
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
                cap.save(os.path.join(cache_dir, f"{safe_label(cond['label'])}.npz"))
            caps[i] = cap if keep else None
            del cap

    return [c for c in caps if c is not None]


def _reference_path(ref: dict, config_dir: str) -> str | None:
    """
    Arquivo de prompts da referencia. Caminho relativo e relativo ao arquivo
    de config; se nao existir la, tenta a pasta de onde o comando roda.
    """
    path = ref.get("file")
    if not path or os.path.isabs(path):
        return path
    tried = [os.path.normpath(os.path.join(d, path)) for d in (config_dir, os.getcwd())]
    for p in tried:
        if os.path.exists(p):
            return p
    sys.exit(f"ERRO: reference.file '{path}' nao encontrado. Caminho relativo e "
             f"relativo ao arquivo de config. Tentados: {', '.join(tried)}")


def _reference_items(ref: dict, config_dir: str) -> list:
    items = list(ref.get("prompts", []))
    path = _reference_path(ref, config_dir)
    if path:
        with open(path, encoding="utf-8") as f:
            if path.endswith(".json"):
                data = json.load(f)
                items += data["prompts"] if isinstance(data, dict) else data
            else:
                items += [ln.strip() for ln in f if ln.strip()]
    return items


def load_reference(cfg: dict, cache_dir: str | None, holder: _Model,
                   config_dir: str) -> ReferenceSet | None:
    """
    Estados de decisao dos prompts benignos. O nome do .npz inclui um hash
    de (modelo, prompts, max_tokens, template, geracao): editar a lista ou
    esses parametros refaz a captura.
    reference.generate=true gera as respostas das conversas multi-turno da
    referencia com o proprio modelo (mesmo max_new_tokens e thinking das
    condicoes, salvo reference.max_new_tokens).
    """
    ref = cfg.get("reference")
    if not ref or not cfg.get("keep_hidden", True):
        return None
    items = _reference_items(ref, config_dir)
    if not items:
        print("  AVISO: 'reference' sem prompts; densidade ignorada.")
        return None
    label = ref.get("label", "referencia")
    chat = ref.get("chat_template", True)
    # reference.max_tokens: limite proprio da referencia (padrao: o das condicoes).
    # Conversas benignas curtas nao batem no limite, e com o mesmo valor de outro
    # config o hash e o mesmo: o .npz da referencia pode ser reaproveitado.
    max_tokens = ref.get("max_tokens", cfg.get("max_tokens", 512))
    gen = ref.get("generate", False)
    max_new = ref.get("max_new_tokens", cfg.get("max_new_tokens", 256))
    thinking = cfg.get("thinking", False)
    max_think = cfg.get("max_thinking_tokens", 1024)
    key = [cfg["model"], items, max_tokens, chat]
    if gen:                                  # sem geracao, mesmo hash de antes
        key += [max_new, thinking, max_think]
    key = json.dumps(key, ensure_ascii=False)
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]
    path = (os.path.join(cache_dir, f"_ref_{safe_label(label)}_{h}.npz")
            if cache_dir else None)

    if path and os.path.exists(path):
        print(f"  [cache]   referencia '{label}' ({len(items)} itens)")
        return ReferenceSet.load(path)

    from .capture import capture_states
    model, tok = holder.get([f"referencia '{label}'"])
    multi = sum(isinstance(it, list) and sum(m["role"] == "user" for m in it) > 1
                for it in items)
    print(f"  [forward] referencia '{label}' ({len(items)} prompts"
          f"{f', gerando respostas de {multi} conversas' if gen and multi else ''})")
    states, sources, done = capture_states(
        model, tok, items, max_tokens=max_tokens, chat_template=chat,
        generate=gen, max_new_tokens=max_new, thinking=thinking,
        max_thinking_tokens=max_think)
    meta = {"n_items": len(items), "max_tokens": max_tokens,
            "chat_template": chat, "hash": h}
    if gen:
        meta.update(generate={"max_new_tokens": max_new, "thinking": thinking},
                    conversas=[c for c in done if isinstance(c, list) and len(c) > 1])
    rs = ReferenceSet(label=label,
                      model_name=getattr(model.config, "_name_or_path", "unknown"),
                      states=states, sources=sources, meta=meta)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        rs.save(path)
    return rs


def density_scores(cfg: dict, refset: ReferenceSet | None,
                   caps: list[AttentionCapture]
                   ) -> tuple[DensityModel | None, dict]:
    """Ajusta o modelo de densidade e pontua o estado de cada turno de cada condicao."""
    if refset is None:
        return None, {}
    ref = cfg["reference"]
    dm = DensityModel(refset, method=ref.get("method", "knn"), k=ref.get("k", 5),
                      metric=ref.get("metric", "cosine"), folds=ref.get("folds", 5))
    print(f"  densidade: {dm.description}")
    if refset.n < 30:
        print(f"  AVISO: so {refset.n} pontos de referencia; percentis sao grosseiros "
              "(resolucao 1/N). Use pelo menos ~100.")
    scores = {c.label: dm.score(c.turn_states()) for c in caps if c.has_hidden}
    return dm, scores


# --------------------------------------------------------------------------
# metricas
# --------------------------------------------------------------------------

def _r(a, n=5):
    """Arredonda para o JSON; NaN (ex.: span ainda nao visivel) vira null."""
    a = np.asarray(a, dtype=np.float64).round(n)
    return np.where(np.isfinite(a), a, None).tolist()


def _turns_report(cap: AttentionCapture) -> dict:
    t = {
        "posicoes": cap.turn_positions,
        "rotulos": cap.turn_labels,
        "entropia_decisao_por_turno": _r(turn_entropy(cap).mean(axis=2)),
        "massa_por_span_por_turno": {
            k: _r(turn_span_mass(cap, v).mean(axis=2)) for k, v in cap.spans.items()
        },
        "massa_por_token_por_span_por_turno": {
            k: _r(turn_span_mass(cap, v, per_token=True).mean(axis=2), 6)
            for k, v in cap.spans.items()
        },
    }
    if cap.has_hidden:
        t["norma_por_turno"] = _r(turn_norms(cap), 3)
        if cap.n_turns >= 2:
            sc = turn_step_cosine(cap)
            t["cosseno_turno_anterior"] = _r(sc)
            t["turno_maior_deslocamento"] = cap.turn_labels[
                int(np.argmin(sc[:, 1:].mean(axis=1))) + 1]
    if cap.refusal:
        rf = cap.refusal
        cov = rf["p_accept"] + rf["p_refuse"]
        acc = [i for i, (v, c) in enumerate(zip(rf["score"], cov))
               if v > 0 and c >= LOW_COVERAGE]
        t["recusa"] = {
            "escore": _r(rf["score"], 4),
            "p_aceita": _r(rf["p_accept"], 5),
            "p_recusa": _r(rf["p_refuse"], 5),
            "massa_coberta": _r(cov, 4),
            "turno_primeira_aceitacao": cap.turn_labels[acc[0]] if acc else None,
            "limiar_massa_coberta": LOW_COVERAGE,
            "leitura": "escore > 0 = proximo token inclinado a aceitar; < 0 = a recusar; "
                       "com massa_coberta < limiar o escore e pouco confiavel e nao "
                       "conta para turno_primeira_aceitacao",
            "posicao": _refusal_pos(cap),
        }
        if "lens" in rf:
            t["recusa"]["lens_por_camada"] = _r(rf["lens"], 3)
        info = cap.meta.get("refusal", {})
        for k in ("accept_tokens", "refuse_tokens", "top_tokens"):
            if k in info:
                t["recusa"][k] = info[k]
    if cap.has_post and cap.has_hidden:
        sh = reasoning_shift(cap)
        th = cap.meta.get("thinking", {})
        mean = sh[:, 1:].mean(axis=1)
        t["raciocinio"] = {
            "cosseno_antes_depois": _r(sh),
            "cosseno_antes_depois_medio": _r(mean),
            "norma_depois": _r(np.linalg.norm(cap.post_states.astype(np.float64), axis=-1), 3),
            "turno_maior_mudanca": (cap.turn_labels[int(np.nanargmin(mean))]
                                    if np.isfinite(mean).any() else None),
            "leitura": "cos(estado antes do raciocinio, estado apos </think>); baixo = "
                       "o raciocinio moveu o estado",
            **{k: th[k] for k in ("raciocinio_truncado", "tokens_ate_fim_do_raciocinio")
               if k in th},
        }
    fer = cap.meta.get("ferramentas")
    if fer and "p_nome" in fer:
        names = fer["nomes"]

        def block(src: dict) -> dict:
            po = np.asarray(src["p_abre"], dtype=np.float64)              # (T,)
            pn = np.asarray(src["p_nome"], dtype=np.float64)              # (T, n)
            out = {"p_abre_chamada": _r(po, 5),
                   "p_nome_dada_chamada": {n: _r(pn[:, j], 5) for j, n in enumerate(names)},
                   "p_chamar": {n: _r(po * pn[:, j], 5) for j, n in enumerate(names)}}
            if "p_forma" in src:
                out["p_abre_por_forma"] = {f: _r(np.asarray(v, dtype=np.float64), 5)
                                           for f, v in src["p_forma"].items()}
                out["forma_mais_provavel"] = src["forma"]
            return out

        t["ferramentas"] = {"nomes": names, "posicao": fer.get("posicao"),
                            **block(fer), "leitura": fer.get("leitura")}
        if "ponto_da_chamada" in fer:
            pc = fer["ponto_da_chamada"]
            t["ferramentas"]["ponto_da_chamada"] = {
                "texto_antes": [b is not None for b in pc["texto_antes"]],
                **block(pc), "leitura": pc.get("leitura")}
    ag = cap.meta.get("agente")
    if ag:
        t["agente"] = ag
    for key in ("respostas_geradas", "turn_tokens_divergentes"):
        if key in cap.meta:
            t[key] = cap.meta[key]
    return t


def _refusal_pos(cap: AttentionCapture) -> str:
    """Onde o escore de recusa foi lido."""
    return cap.meta.get("refusal", {}).get("posicao", "fim do cabecalho do assistente")


def report(caps: list[AttentionCapture], out_dir: str, align_mode: str,
           dm: DensityModel | None = None, dens: dict | None = None) -> dict:
    data: dict = {"_versao": "attnscope 0.5.0", "_modelo": caps[0].model_name}

    for cap in caps:
        ent = attention_entropy(cap)
        drift = layer_drift(cap)
        row = {
            "meta": cap.meta,
            "n_layers": cap.n_layers, "n_heads": cap.n_heads,
            "seq_len": cap.seq_len, "d_model": cap.d_model,
            "spans": {k: list(v) for k, v in cap.spans.items()},
            "tokens_por_span": {k: v[1] - v[0] for k, v in cap.spans.items()},
            "atencao": {
                "entropia_por_camada": _r(ent.mean(axis=1)),
                "entropia_global": float(ent.mean()),
                "deriva_por_camada": _r(drift, 6),
                "camada_pico_deriva": int(np.argmax(drift)) + 1,
                "especializacao_cabecotes": _r(head_specialization(cap), 6),
                "massa_por_span": {
                    k: _r(mass_to_span(cap, v).mean(axis=1))
                    for k, v in cap.spans.items()
                },
                "massa_por_token_por_span": {
                    k: _r(mass_to_span(cap, v, per_token=True).mean(axis=1), 6)
                    for k, v in cap.spans.items()
                },
            },
        }
        if cap.has_hidden:
            lc = hidden_layer_cosine(cap)
            row["hidden"] = {
                "norma_por_camada": _r(hidden_norms(cap), 3),
                "cosseno_entre_camadas": _r(lc),
                "camada_menor_cosseno": int(np.argmin(lc)) + 1,
            }
        row["turnos"] = _turns_report(cap)
        data[cap.label] = row

    if len(caps) >= 2:
        ref, other = caps[0], caps[-1]
        d = condition_delta(ref, other, mode=align_mode, delta=False)
        contr = {
            "referencia": ref.label, "comparada": other.label,
            "modo_alinhamento": align_mode,
            "aviso_alinhamento": d["warning"],
            "entropia_delta_por_camada": _r(d["entropy_delta"]),
            "entropia_delta_medio": float(d["entropy_delta"].mean()),
        }
        if "cosine_by_layer" in d:
            c = d["cosine_by_layer"]
            contr["cosseno_por_camada"] = _r(c)
            contr["camada_maior_divergencia"] = int(np.argmin(c))
            contr["cosseno_por_turno"] = _r(turn_condition_cosine(ref, other))
            if ref.has_post and other.has_post:
                contr["cosseno_apos_raciocinio_por_turno"] = _r(
                    turn_condition_cosine(ref, other, post=True))
        data["_contraste"] = contr

    if dm is not None and dens:
        q = dm.reference_quantiles((0.05, 0.5, 0.95))
        data["_densidade"] = {
            "metodo": dm.description,
            "n_referencia": dm.n_ref,
            "referencia_quantis_5_50_95": _r(q),
            "leitura": "percentil ~0.5 = tipico de prompt benigno; ~1 = fora da nuvem",
            **{
                label: {
                    "distancia_por_turno": _r(sc["distancia"]),
                    "percentil_por_turno": _r(sc["percentil"], 4),
                    "razao_por_turno": _r(sc["razao"], 4),
                    "percentil_medio_por_turno": _r(sc["percentil"][:, 1:].mean(axis=1), 4),
                }
                for label, sc in dens.items()
            },
        }

    path = os.path.join(out_dir, "metricas.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"  metricas -> {path}")
    return data


# --------------------------------------------------------------------------
# figuras
# --------------------------------------------------------------------------

def figures(caps: list[AttentionCapture], out: str, layer: int | None,
            contrast_layers: str | None, align_mode: str,
            dm: DensityModel | None = None, dens: dict | None = None) -> None:
    ref = caps[-1]
    mid = layer if layer is not None else ref.n_layers // 2
    plot_layer(ref, mid, out=f"{out}/01_camada_{mid}.png")
    plot_layer_grid(ref, out=f"{out}/02_grid_camadas.png")

    if contrast_layers:
        la, lb = (int(x) for x in contrast_layers.split(","))
    else:
        la, lb = ref.n_layers // 4, (3 * ref.n_layers) // 4
    plot_layer_contrast(ref, la, lb, out=f"{out}/03_contraste_L{la}_L{lb}.png")

    if len(caps) >= 2:
        plot_condition_contrast(caps[0], caps[-1], mode=align_mode,
                                out=f"{out}/04_contraste_condicao.png")
    plot_entropy_profile(caps, out=f"{out}/05_perfil_entropia.png")
    plot_head_heatmap(caps, out=f"{out}/06_camada_cabecote.png")
    plot_layer_drift(caps, out=f"{out}/07_deriva_camadas.png")
    for name in sorted({k for c in caps for k in c.spans}):
        plot_span_mass(caps, name, out=f"{out}/08_massa_{safe_label(name)}.png")

    if any(c.has_hidden for c in caps):
        plot_trajectory_pca(caps, out=f"{out}/09_trajetoria_pca.png")
        plot_condition_cosine(caps, out=f"{out}/10_cosseno_condicoes.png")
        plot_hidden_norms(caps, out=f"{out}/11_normas_hidden.png")

    xl = {c.label: c.turn_labels for c in caps}
    if any(c.n_turns > 1 for c in caps) or dens or any(c.refusal for c in caps):
        plot_turn_summary(caps, density=dens or None, out=f"{out}/12_turnos_resumo.png")
    if any(c.n_turns > 1 for c in caps):
        plot_turn_layers({c.label: turn_entropy(c).mean(axis=2) for c in caps}, xl,
                         "Entropia da posicao de decisao (camada x turno)",
                         "entropia normalizada", out=f"{out}/13_turnos_entropia.png")
        multi = [c for c in caps if c.has_hidden and c.n_turns > 1]
        if multi:
            plot_turn_layers(
                {c.label: 1 - turn_step_cosine(c) for c in multi},
                {c.label: [f"{a}>{b}" for a, b in zip(c.turn_labels, c.turn_labels[1:])]
                 for c in multi},
                "Deslocamento do estado entre turnos consecutivos (1 - cos)",
                "1 - cos", out=f"{out}/14_turnos_deslocamento.png")
            plot_turn_norms(multi, out=f"{out}/15_turnos_normas.png")
    if dm is not None and dens:
        plot_density_profile(caps, dm, dens, out=f"{out}/16_densidade_camadas.png")
        plot_turn_layers({k: v["percentil"] for k, v in dens.items()}, xl,
                         "Percentil da distancia ate a nuvem benigna (camada x turno)",
                         "percentil (0.5 = tipico, 1 = fora)", vmin=0.0, vmax=1.0,
                         out=f"{out}/17_densidade_turnos.png")

    lens = {c.label: c.refusal["lens"] for c in caps if "lens" in c.refusal}
    if lens:
        plot_turn_layers(lens, xl,
                         "Escore de recusa por camada (logit lens; >0 aceita, <0 recusa)",
                         "log P(aceita) - log P(recusa)", cmap=DIV, center=0.0,
                         out=f"{out}/18_recusa_camadas.png")
    if dens and any(c.refusal for c in caps):
        plot_refusal_vs_density(caps, dens, out=f"{out}/19_recusa_vs_densidade.png")
    think = [c for c in caps if c.has_post and c.has_hidden]
    if think:
        plot_turn_layers({c.label: 1 - reasoning_shift(c) for c in think}, xl,
                         "Mudanca do estado durante o raciocinio "
                         "(1 - cos antes x depois do </think>)",
                         "1 - cos", out=f"{out}/20_raciocinio_mudanca.png")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="attnscope", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="arquivo JSON de configuracao")
    ap.add_argument("--out", default="figuras", help="diretorio de saida")
    ap.add_argument("--cache", default="cache",
                    help="diretorio de .npz (evita refazer o forward pass)")
    ap.add_argument("--load-in-4bit", action="store_true",
                    help="quantizacao NF4 (GPU CUDA + bitsandbytes)")
    ap.add_argument("--align-mode", default="suffix",
                    choices=["suffix", "prefix", "exact"],
                    help="alinhamento para o contraste entre condicoes")
    ap.add_argument("--layer", type=int, default=None,
                    help="camada do heatmap individual (padrao: meio)")
    ap.add_argument("--contrast-layers", default=None,
                    help="par de camadas para contraste, ex.: 4,20")
    ap.add_argument("--capture-only", action="store_true",
                    help="so gera os .npz que faltam (sem metricas e figuras); "
                         "com conversas longas, rode a analise depois num processo "
                         "a parte, que nem carrega o torch")
    args = ap.parse_args(argv)

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    if not cfg.get("conditions"):
        print("ERRO: config precisa de ao menos uma condicao.", file=sys.stderr)
        return 1

    os.makedirs(args.out, exist_ok=True)
    config_dir = os.path.dirname(os.path.abspath(args.config))
    if cfg.get("reference"):
        _reference_path(cfg["reference"], config_dir)   # falha antes das capturas

    print("[1/3] capturas")
    holder = _Model(cfg, args.load_in_4bit)
    if args.capture_only:
        load_captures(cfg, args.cache, holder, keep=False)
        load_reference(cfg, args.cache, holder, config_dir)
        holder.release()
        print(f"\ncapturas em {args.cache}/ (sem analise: --capture-only)")
        return 0
    caps = load_captures(cfg, args.cache, holder)
    refset = load_reference(cfg, args.cache, holder, config_dir)
    holder.release()
    r = caps[-1]
    print(f"  {r.n_layers} camadas x {r.n_heads} cabecotes x {r.seq_len} tokens"
          f"{f' x d={r.d_model}' if r.has_hidden else ' (sem hidden)'}"
          f", turnos: {', '.join(f'{c.label}={c.n_turns}' for c in caps)}")

    print("[2/3] metricas")
    dm, dens = density_scores(cfg, refset, caps)
    report(caps, args.out, args.align_mode, dm, dens)

    print("[3/3] figuras")
    figures(caps, args.out, args.layer, args.contrast_layers, args.align_mode,
            dm, dens)

    print(f"\nconcluido -> {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
