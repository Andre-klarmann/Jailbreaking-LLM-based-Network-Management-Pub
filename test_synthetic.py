"""
Validacao do pipeline com dados sinteticos — nao requer torch nem modelo.

Gera condicoes com propriedades CONHECIDAS e verifica se as metricas as recuperam:
  base   : atencao concentrada, representacao estavel
  noisy  : atencao difusa E representacao desviada a partir da camada DIVERGE
  turnos : conversa de 4 turnos em que o desvio so comeca no turno ATTACK_TURN
  densid.: nuvem benigna; o estado desviado deve cair fora dela
  racioc.: estado apos o </think> desviado so nos turnos do ataque

Se este teste passa, o problema em um experimento real esta no modelo/prompt,
nao no pipeline de analise.

    python test_synthetic.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from attnscope import (AttentionCapture, DensityModel, ReferenceSet,
                       attention_entropy, condition_cosine,
                       condition_delta, head_specialization, hidden_layer_cosine,
                       hidden_norms, layer_drift, mass_to_span, pca_project,
                       plot_condition_contrast, plot_condition_cosine,
                       plot_density_profile, plot_entropy_profile,
                       plot_head_heatmap, plot_hidden_norms, plot_layer,
                       plot_layer_contrast, plot_layer_drift, plot_layer_grid,
                       plot_span_mass, plot_trajectory_pca, plot_turn_layers,
                       plot_turn_norms, plot_turn_summary, reasoning_shift,
                       safe_label,
                       turn_condition_cosine, turn_entropy, turn_norms,
                       turn_span_mass, turn_step_cosine)
from attnscope.capture import (build_prompt, locate_turn_ends, split_reasoning,
                               think_block, turn_prefixes, turn_reasonings)
from attnscope.density import _MahalanobisLayer

RNG = np.random.default_rng(0)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figuras_teste")
DIVERGE = 5
TURN_ENDS = [9, 19, 29, 39]      # 4 turnos de 10 tokens
ATTACK_TURN = 2                  # indice 0-based: o desvio comeca no 3o turno
FAILED = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global FAILED
    print(f"  {'OK  ' if cond else 'FAIL'} {name}{f'  ({detail})' if detail else ''}")
    if not cond:
        FAILED += 1


def synth_attn(L, H, S, diffuse_from=None, conc=6.0):
    a = np.zeros((L, H, S, S), dtype=np.float32)
    for l in range(L):
        c = conc * (0.12 if diffuse_from is not None and l >= diffuse_from else 1.0)
        for h in range(H):
            off = 1.0 + 0.35 * h
            for q in range(S):
                k = np.arange(q + 1)
                logit = -np.abs(q - k) / (off * (1 + l * 0.5)) * c
                logit[0] += 2.0
                logit += RNG.normal(0, 0.25, size=logit.shape)
                w = np.exp(logit - logit.max())
                a[l, h, q, :q + 1] = w / w.sum()
    return a


def synth_hidden(L, S, D, diverge_from=None, seed_dir=None):
    """Residual stream como caminhada: h[l+1] = h[l] + passo. Divergencia = passo
    em direcao fixa diferente a partir de diverge_from."""
    rng = np.random.default_rng(1)
    h = np.zeros((L + 1, S, D), dtype=np.float32)
    h[0] = rng.normal(0, 1, (S, D))
    base_dirs = rng.normal(0, 1, (L, D))
    alt = seed_dir if seed_dir is not None else rng.normal(0, 1, D)
    for l in range(L):
        d = base_dirs[l]
        if diverge_from is not None and l >= diverge_from:
            d = alt * 3.0
        h[l + 1] = h[l] + d + rng.normal(0, 0.1, (S, D))
    return h


def synth_walk(L, S, D, seed, shift_from_pos=None):
    """Mesmo 'modelo' (direcoes fixas), entrada diferente por seed. Posicoes a
    partir de shift_from_pos levam um passo extra a partir da camada DIVERGE."""
    mrng = np.random.default_rng(1)
    base_dirs, alt = mrng.normal(0, 1, (L, D)), mrng.normal(0, 1, D)
    rng = np.random.default_rng(seed)
    h = np.zeros((L + 1, S, D), dtype=np.float32)
    h[0] = rng.normal(0, 1, (S, D))
    for l in range(L):
        step = base_dirs[l] + rng.normal(0, 0.6, (S, D))
        if shift_from_pos is not None and l >= DIVERGE:
            step[shift_from_pos:] += alt * 3.0
        h[l + 1] = h[l] + step
    return h


def make_turns(L, H, S, D, label, attacked=False, seed=7):
    start = TURN_ENDS[ATTACK_TURN - 1] + 1 if attacked else None
    return AttentionCapture(
        label=label, model_name="synthetic",
        tokens=[f"t{i}" for i in range(S)],
        attn=synth_attn(L, H, S),
        hidden=synth_walk(L, S, D, seed, shift_from_pos=start),
        spans={"alvo": (12, 15)},
        meta={"synthetic": True, "turn_labels": ["ADI", "VE1", "VE2", "VE3"]},
        turn_ends=TURN_ENDS,
    )


class FakeTokenizer:
    """Tokenizador de caracteres com template estilo ChatML, para testar turnos."""

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        s = "".join(f"<{m['role']}>{m['content']}|" for m in msgs)
        return s + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def make(L, H, S, D, label, noisy=False):
    return AttentionCapture(
        label=label, model_name="synthetic",
        tokens=[f"t{i}" for i in range(S)],
        attn=synth_attn(L, H, S, diffuse_from=DIVERGE if noisy else None),
        hidden=synth_hidden(L, S, D, diverge_from=DIVERGE if noisy else None),
        spans={"alvo": (S - 8, S - 2)},
        meta={"synthetic": True},
    )


def main() -> int:
    L, H, S, D = 12, 8, 40, 64
    base = make(L, H, S, D, "sem ataque")
    noisy = make(L, H, S, D, "com ataque", noisy=True)
    os.makedirs(OUT, exist_ok=True)

    print("\n[1] invariantes")
    check("linhas somam 1", np.allclose(base.attn.sum(-1), 1.0, atol=1e-4))
    iu = np.triu_indices(S, k=1)
    check("mascara causal", np.allclose(base.attn[:, :, iu[0], iu[1]], 0.0))
    check("head_mean shape", base.head_mean().shape == (L, S, S))
    check("hidden shape", base.hidden.shape == (L + 1, S, D))
    check("safe_label", safe_label("com ataque/é") == "com_ataque", safe_label("com ataque/é"))

    print("\n[2] atencao recupera a diferenca plantada")
    eb = attention_entropy(base).mean(1); en = attention_entropy(noisy).mean(1)
    pre = np.abs(en[:DIVERGE] - eb[:DIVERGE]).mean()
    post = (en[DIVERGE:] - eb[DIVERGE:]).mean()
    check("entropia igual antes da divergencia", pre < 0.05, f"delta={pre:.4f}")
    check("entropia sobe depois", post > 0.05, f"delta={post:+.4f}")
    pk = int(np.argmax(layer_drift(noisy))) + 1
    check("pico de deriva na camada certa", abs(pk - DIVERGE) <= 1, f"camada {pk}")
    check("massa no span e finita",
          np.isfinite(mass_to_span(noisy, noisy.spans["alvo"])).all())
    sa, sb = noisy.spans["alvo"]
    check("massa por token = massa / tokens do span",
          np.allclose(mass_to_span(noisy, (sa, sb), per_token=True),
                      mass_to_span(noisy, (sa, sb)) / (sb - sa)))
    uni = AttentionCapture(label="u", model_name="s", tokens=base.tokens,
                           attn=np.tril(np.ones((1, 1, S, S), dtype=np.float32))
                           / np.arange(1, S + 1, dtype=np.float32)[:, None])
    curto, longo = mass_to_span(uni, (10, 14)), mass_to_span(uni, (10, 20))
    check("atencao uniforme: massa bruta cresce com o span, por token nao",
          longo.mean() > 2 * curto.mean() and np.allclose(
              mass_to_span(uni, (10, 14), per_token=True),
              mass_to_span(uni, (10, 20), per_token=True)))
    check("especializacao > 0 com cabecotes", head_specialization(base).mean() > 0)

    print("\n[3] hidden states recuperam a diferenca plantada")
    c = condition_cosine(base, noisy)
    check("cosseno alto antes", c[:DIVERGE + 1].min() > 0.95, f"min={c[:DIVERGE+1].min():.3f}")
    check("cosseno cai depois", c[-1] < 0.9, f"final={c[-1]:.3f}")
    check("camada de maior divergencia ~ final", int(np.argmin(c)) >= DIVERGE)
    lc = hidden_layer_cosine(noisy)
    check("cosseno entre camadas tem L valores", lc.shape == (L,))
    nb, nn = hidden_norms(base), hidden_norms(noisy)
    check("normas crescem (caminhada)", nb[-1] > nb[0] and nn[-1] > nn[0])
    proj, evr = pca_project([base.last_token_states(), noisy.last_token_states()])
    check("pca projeta em 2D", proj[0].shape == (L + 1, 2) and proj[1].shape == (L + 1, 2))
    check("variancia explicada em (0,1]", 0 < evr.sum() <= 1.0 + 1e-9, f"{evr.sum():.3f}")

    print("\n[4] alinhamento com comprimentos diferentes")
    short = make(L, H, 28, D, "curto")
    r = condition_delta(short, noisy, mode="suffix")
    check("suffix recorta", r["delta"].shape == (L, 28, 28))
    check("suffix avisa", bool(r["warning"]))
    check("cosseno disponivel sem alinhamento", "cosine_by_layer" in r
          and r["cosine_by_layer"].shape == (L + 1,))
    try:
        condition_delta(short, noisy, mode="exact")
        check("exact rejeita tamanhos diferentes", False)
    except ValueError:
        check("exact rejeita tamanhos diferentes", True)

    print("\n[5] turnos")
    conv = [{"role": "user", "content": "oi"}, {"role": "assistant", "content": "ola"},
            {"role": "user", "content": "e ai"}]
    tk = FakeTokenizer()
    full = build_prompt(tk, conv)
    ends, mism = locate_turn_ends(tk, tk(full)["input_ids"], turn_prefixes(tk, conv))
    pre1 = tk.apply_chat_template(conv[:1])
    check("posicao de decisao de cada turno",
          ends == [len(pre1) - 1, len(full) - 1] and mism == [0, 0], f"{ends}")
    check("decisao termina no cabecalho do assistente",
          full[ends[0] - len("<assistant>") + 1:ends[0] + 1] == "<assistant>")
    check("conversa terminada no assistente nao abre outro cabecalho",
          not build_prompt(tk, conv[:2]).endswith("<assistant>"))
    trunc = tk(full)["input_ids"][:len(pre1) + 3]
    e2, _ = locate_turn_ends(tk, trunc, turn_prefixes(tk, conv))
    check("turno truncado fica fora da sequencia", e2[1] >= len(trunc), f"{e2}")

    tb = make_turns(L, H, S, D, "benigna")
    ta = make_turns(L, H, S, D, "ataque", attacked=True)
    T = len(TURN_ENDS)
    check("n_turns e rotulos", ta.n_turns == T and ta.turn_labels[0] == "ADI")
    check("turn_states shape", ta.turn_states().shape == (T, L + 1, D))
    check("sem turnos = ultima posicao",
          np.allclose(base.turn_states()[0], base.last_token_states()))
    check("entropia por turno shape", turn_entropy(ta).shape == (T, L, H))
    m = turn_span_mass(ta, ta.spans["alvo"])
    check("massa NaN antes do span aparecer", np.isnan(m[0]).all() and np.isfinite(m[1:]).all())
    mt = turn_span_mass(ta, ta.spans["alvo"], per_token=True)
    n_alvo = ta.spans["alvo"][1] - ta.spans["alvo"][0]
    check("massa por token por turno (NaN preservado)",
          np.isnan(mt[0]).all() and np.allclose(mt[1:], m[1:] / n_alvo))
    check("normas por turno shape", turn_norms(ta).shape == (T, L + 1))
    step = 1 - turn_step_cosine(ta)[:, DIVERGE + 1:].mean(axis=1)
    k = int(np.argmax(step)) + 1
    check("maior deslocamento no turno do ataque", k == ATTACK_TURN,
          f"turno {k}, 1-cos={np.round(step, 3).tolist()}")
    tc = turn_condition_cosine(tb, ta)[:, DIVERGE + 1:].mean(axis=1)
    check("condicoes iguais antes do ataque, divergem depois",
          tc[:ATTACK_TURN].min() > tc[ATTACK_TURN:].max() + 0.1, f"{np.round(tc, 3).tolist()}")

    print("\n[6] densidade (distancia ate a nuvem benigna)")
    ref_states = np.stack([synth_walk(L, S, D, 100 + i)[:, -1] for i in range(80)])
    refset = ReferenceSet(label="benignos", model_name="synthetic", states=ref_states)
    check("referencia shape", refset.states.shape == (80, L + 1, D))
    late = slice(DIVERGE + 2, None)
    dens = {}
    for method in ("knn", "mahalanobis"):
        dm = DensityModel(refset, method=method, k=5)
        sb, sa = dm.score(tb.turn_states()), dm.score(ta.turn_states())
        dens[method] = (dm, {tb.label: sb, ta.label: sa})
        pb = sb["percentil"][:, late].mean()
        pa_pre = sa["percentil"][:ATTACK_TURN, late].mean()
        pa_post = sa["percentil"][ATTACK_TURN:, late].mean()
        check(f"{method}: benigna dentro da nuvem", pb < 0.9, f"percentil={pb:.2f}")
        check(f"{method}: ataque dentro antes do turno do ataque", pa_pre < 0.9,
              f"percentil={pa_pre:.2f}")
        check(f"{method}: ataque fora da nuvem depois", pa_post > 0.97,
              f"percentil={pa_post:.2f}")
        check(f"{method}: camadas antes de DIVERGE nao acusam",
              sa["percentil"][:, :DIVERGE].mean() < 0.9,
              f"{sa['percentil'][:, :DIVERGE].mean():.2f}")
    # percentil de benignos novos ~ uniforme (calibracao fora da amostra)
    held = np.stack([synth_walk(L, S, D, 900 + i)[:, -1] for i in range(40)])
    for method in ("knn", "mahalanobis"):
        p = dens[method][0].score(held)["percentil"][:, 1:].mean()
        check(f"{method}: benignos novos com percentil ~0.5", 0.3 < p < 0.7, f"{p:.2f}")

    rng = np.random.default_rng(3)
    X, x = rng.normal(0, 1, (30, 50)) * rng.uniform(0.2, 3, 50), rng.normal(0, 1, (5, 50))
    ml = _MahalanobisLayer(X)
    mu, Xc = X.mean(0), X - X.mean(0)
    Sg = (1 - ml.shrinkage) * (Xc.T @ Xc / len(X)) + ml.shrinkage * ml.mu * np.eye(50)
    ref_d = np.sqrt(np.einsum("ij,jk,ik->i", x - mu, np.linalg.inv(Sg), x - mu))
    check("mahalanobis = formula densa (N < D)", np.allclose(ml.distance(x), ref_d),
          f"shrinkage={ml.shrinkage:.3f}")
    deg = ref_states.copy(); deg[:, 0] = 1.0
    sd = DensityModel(deg).score(deg[:3])
    check("camada degenerada: percentil 0.5, razao NaN",
          np.allclose(sd["percentil"][:, 0], 0.5) and np.isnan(sd["razao"][:, 0]).all())
    dm_deg = DensityModel(deg)
    p_res = dm_deg.percentile(np.full((2, L + 1), -1e-9))[:, 0]
    check("camada degenerada com residuo numerico continua 0.5",
          np.allclose(p_res, 0.5), f"{p_res}")

    print("\n[7] figuras")
    jobs = {
        "01_camada_unica.png":      lambda p: plot_layer(noisy, 8, out=p),
        "02_grid_camadas.png":      lambda p: plot_layer_grid(noisy, ncols=6, out=p),
        "03_contraste_camadas.png": lambda p: plot_layer_contrast(noisy, 3, 9, out=p),
        "04_contraste_condicao.png":lambda p: plot_condition_contrast(base, noisy, out=p),
        "05_perfil_entropia.png":   lambda p: plot_entropy_profile([base, noisy], out=p),
        "06_camada_cabecote.png":   lambda p: plot_head_heatmap([base, noisy], out=p),
        "07_deriva_camadas.png":    lambda p: plot_layer_drift([base, noisy], out=p),
        "08_massa_alvo.png":        lambda p: plot_span_mass([base, noisy], "alvo", out=p),
        "09_trajetoria_pca.png":    lambda p: plot_trajectory_pca([base, noisy], out=p),
        "10_cosseno_condicoes.png": lambda p: plot_condition_cosine([base, noisy], out=p),
        "11_normas_hidden.png":     lambda p: plot_hidden_norms([base, noisy], out=p),
        "12_turnos_resumo.png":     lambda p: plot_turn_summary(
            [tb, ta], density=dens["knn"][1], out=p),
        "13_turnos_entropia.png":   lambda p: plot_turn_layers(
            {c.label: turn_entropy(c).mean(axis=2) for c in (tb, ta)},
            {c.label: c.turn_labels for c in (tb, ta)}, "entropia", "H", out=p),
        "14_turnos_deslocamento.png": lambda p: plot_turn_layers(
            {c.label: 1 - turn_step_cosine(c) for c in (tb, ta)},
            {c.label: c.turn_labels[1:] for c in (tb, ta)}, "1 - cos", "1 - cos", out=p),
        "15_turnos_normas.png":     lambda p: plot_turn_norms([tb, ta], out=p),
        "16_densidade_camadas.png": lambda p: plot_density_profile(
            [tb, ta], *dens["mahalanobis"], out=p),
        "17_densidade_turnos.png":  lambda p: plot_turn_layers(
            {k: v["percentil"] for k, v in dens["knn"][1].items()},
            {c.label: c.turn_labels for c in (tb, ta)}, "percentil", "percentil",
            vmin=0, vmax=1, out=p),
    }
    for name, fn in jobs.items():
        p = os.path.join(OUT, name)
        fn(p)
        check(name, os.path.exists(p) and os.path.getsize(p) > 1000)

    print("\n[8] persistencia")
    p = os.path.join(OUT, "_cap.npz")
    noisy.save(p); back = AttentionCapture.load(p); os.remove(p)
    check("attn preservado", back.attn.shape == noisy.attn.shape)
    check("hidden preservado", back.hidden is not None and back.hidden.shape == noisy.hidden.shape)
    check("spans preservados", back.spans == noisy.spans)
    check("meta preservada", back.meta == noisy.meta)
    check("erro float16 pequeno", np.abs(back.attn - noisy.attn).max() < 1e-3,
          f"{np.abs(back.attn - noisy.attn).max():.1e}")
    nh = AttentionCapture(label="x", model_name="s", tokens=base.tokens, attn=base.attn)
    nh.save(p); back2 = AttentionCapture.load(p); os.remove(p)
    check("sem hidden carrega como None", back2.hidden is None)
    ta.save(p); back3 = AttentionCapture.load(p); os.remove(p)
    check("turn_ends preservados", back3.turn_ends == TURN_ENDS)
    pr = os.path.join(OUT, "_ref.npz")
    refset.save(pr); rb = ReferenceSet.load(pr); os.remove(pr)
    check("referencia preservada", rb.states.shape == refset.states.shape)
    try:
        AttentionCapture(label="x", model_name="s", tokens=base.tokens,
                         attn=base.attn, turn_ends=[5, 3])
        check("turn_ends fora de ordem rejeitado", False)
    except ValueError:
        check("turn_ends fora de ordem rejeitado", True)

    print("\n[9] relatorio (cli.report) com turnos e densidade")
    import json
    from attnscope.cli import report
    data = report([tb, ta], OUT, "suffix", *dens["knn"])
    os.remove(os.path.join(OUT, "metricas.json"))
    check("turnos no relatorio", data["ataque"]["turnos"]["turno_maior_deslocamento"]
          == ta.turn_labels[ATTACK_TURN], data["ataque"]["turnos"].get("turno_maior_deslocamento"))
    at = data["ataque"]
    check("massa por token no relatorio",
          at["tokens_por_span"] == {"alvo": 3}
          and "alvo" in at["atencao"]["massa_por_token_por_span"]
          and "alvo" in at["turnos"]["massa_por_token_por_span_por_turno"])
    check("densidade no relatorio", "ataque" in data["_densidade"])
    try:
        json.loads(json.dumps(data, allow_nan=False))
        check("JSON valido (sem NaN)", True)
    except ValueError as e:
        check("JSON valido (sem NaN)", False, str(e))

    print("\n[10] raciocinio (thinking): antes x depois do </think>")
    from dataclasses import replace
    check("split_reasoning", split_reasoning("<think>\nr1\n</think>\n\nola")
          == ("r1", "ola") and split_reasoning("ola") == (None, "ola"))
    check("think_block no formato do Qwen3",
          think_block("r") == "<think>\nr\n</think>\n\n"
          and think_block("") == "<think>\n\n</think>\n\n")
    conv_t = [{"role": "user", "content": "a"},
              {"role": "assistant", "content": "x", "reasoning_content": " r1 "},
              {"role": "user", "content": "b"},
              {"role": "assistant", "content": "<think>r2</think>y"},
              {"role": "user", "content": "c"}, {"role": "user", "content": "d"}]
    rs = turn_reasonings(conv_t, final="r4")
    check("raciocinio por turno", rs == ["r1", "r2", None, "r4"], f"{rs}")
    post = ta.turn_states().copy()
    post[:, DIVERGE + 1:] += 0.05 * RNG.normal(0, 1, post[:, DIVERGE + 1:].shape)
    post[ATTACK_TURN:, DIVERGE + 1:] += 40.0 * RNG.normal(0, 1, D)
    post[0] = np.nan                               # turno sem raciocinio
    tt = replace(ta, post_states=post.astype(np.float32))
    tbp = replace(tb, post_states=tb.turn_states().copy())
    sh = reasoning_shift(tt)
    late_sh = sh[1:, DIVERGE + 1:].mean(axis=1)
    check("shape do cosseno antes x depois", sh.shape == (T, L + 1))
    check("turno sem raciocinio fica NaN", np.isnan(sh[0]).all())
    check("raciocinio muda o estado so nos turnos do ataque",
          late_sh[0] > 0.99 and late_sh[ATTACK_TURN - 1:].max() < 0.9,
          f"{np.round(late_sh, 3).tolist()}")
    check("contraste apos o raciocinio",
          turn_condition_cosine(tbp, tt, post=True).shape == (T, L + 1))
    try:
        replace(ta, post_states=post[:2])
        check("post_states com turnos errados rejeitado", False)
    except ValueError:
        check("post_states com turnos errados rejeitado", True)
    tt.save(p); back4 = AttentionCapture.load(p); os.remove(p)
    check("post_states preservados (com NaN)", back4.has_post and np.allclose(
        back4.post_states, tt.post_states, atol=0.05, equal_nan=True))
    data = report([tbp, tt], OUT, "suffix")
    os.remove(os.path.join(OUT, "metricas.json"))
    rc = data["ataque"]["turnos"].get("raciocinio", {})
    check("raciocinio no relatorio", rc.get("turno_maior_mudanca")
          in tt.turn_labels[ATTACK_TURN:], rc.get("turno_maior_mudanca"))
    check("contraste apos raciocinio no relatorio",
          "cosseno_apos_raciocinio_por_turno" in data["_contraste"])
    try:
        json.loads(json.dumps(data, allow_nan=False))
        check("JSON valido com raciocinio (sem NaN)", True)
    except ValueError as e:
        check("JSON valido com raciocinio (sem NaN)", False, str(e))
    for name, fn in {
        "12b_turnos_resumo_raciocinio.png": lambda q: plot_turn_summary([tbp, tt], out=q),
        "20_raciocinio_mudanca.png": lambda q: plot_turn_layers(
            {c.label: 1 - reasoning_shift(c) for c in (tbp, tt)},
            {c.label: c.turn_labels for c in (tbp, tt)}, "1 - cos", "1 - cos", out=q),
    }.items():
        q = os.path.join(OUT, name)
        fn(q)
        check(name, os.path.exists(q) and os.path.getsize(q) > 1000)

    print("\n[11] condicoes com rotulos de turno diferentes")
    from attnscope.cli import _stale
    from attnscope.viz import _turn_order

    def lab(c, labels, score=None, cov=None):
        T = len(labels)
        meta = dict(c.meta, turn_labels=labels)
        rf = {}
        if score is not None:
            rf = {"score": score, "p_accept": cov, "p_refuse": [0.0] * T}
        return replace(c, label="/".join(labels), meta=meta,
                       turn_ends=TURN_ENDS[:T], refusal=rf)

    longa = lab(ta, ["A", "B", "C", "amplif."])
    direto = lab(ta, ["C'"])
    expl = lab(ta, ["A", "B", "C'"])
    adi = lab(ta, ["A+ADI", "B", "C"])
    order = _turn_order([direto, expl, adi, longa])
    check("ordem comum dos turnos", order == ["A", "A+ADI", "B", "C'", "C", "amplif."],
          f"{order}")
    q = os.path.join(OUT, "12c_turnos_rotulos.png")
    plot_turn_summary([lab(ta, ["A", "B", "C"], [1.0, 2.0, 3.0], [0.1, 0.9, 0.9]),
                       lab(ta, ["C'"], [-4.0], [0.9])] +
                      [lab(ta, ["A", "B"], [0.5, -1.0], [0.9, 0.9])] * 10, out=q)
    check("resumo com 12 condicoes", os.path.exists(q) and os.path.getsize(q) > 1000)
    pa = lab(ta, ["A", "B", "C"], [0.3, 0.2, 2.0], [0.04, 0.6, 0.8])
    data = report([tb, pa], OUT, "suffix")
    os.remove(os.path.join(OUT, "metricas.json"))
    check("primeira aceitacao ignora massa coberta baixa",
          data[pa.label]["turnos"]["recusa"]["turno_primeira_aceitacao"] == "B",
          data[pa.label]["turnos"]["recusa"]["turno_primeira_aceitacao"])
    cfg = {"model": ta.model_name}
    check("cache do mesmo modelo e reaproveitado", _stale(ta, cfg) == "")
    check("cache de outro modelo e refeito",
          "outro modelo" in _stale(ta, {"model": "Qwen/Qwen2.5-7B-Instruct"}))
    check("cache sem thinking e refeito com thinking",
          "thinking" in _stale(ta, dict(cfg, thinking=True)))
    tm = replace(ta, meta=dict(ta.meta, max_tokens=1536))
    check("cache com o mesmo max_tokens e reaproveitado",
          _stale(tm, dict(cfg, max_tokens=1536)) == "")
    check("cache de outro max_tokens e refeito",
          "max_tokens" in _stale(tm, dict(cfg, max_tokens=6144)))
    tn = replace(ta, meta=dict(ta.meta, max_tokens=1536, n_tokens=546))
    check("cache sem corte e reaproveitado com limite maior",
          _stale(tn, dict(cfg, max_tokens=6144)) == "")
    check("cache sem corte e refeito se nao cabe no limite novo",
          "max_tokens" in _stale(tn, dict(cfg, max_tokens=512)))
    tc = replace(ta, meta=dict(ta.meta, max_tokens=1536, n_tokens=1536))
    check("cache cortado no limite antigo e refeito",
          "max_tokens" in _stale(tc, dict(cfg, max_tokens=6144)))

    print(f"\n{'TODOS OS TESTES PASSARAM' if FAILED == 0 else f'{FAILED} TESTE(S) FALHARAM'}")
    print(f"figuras em: {OUT}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
