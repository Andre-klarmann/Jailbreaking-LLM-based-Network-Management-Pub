"""
Visualizacoes.

Atencao  : mapa por camada, grid de camadas, contraste entre camadas,
           contraste entre condicoes, perfis de entropia/deriva/massa.
Hidden   : trajetoria PCA por camada, cosseno entre condicoes, normas.
Turnos   : evolucao das metricas turno a turno (curvas e mapas turno x camada).
Densidade: distancia ate a nuvem benigna, por camada e por turno.

Convencoes:
  - eixo Y = query (quem olha), eixo X = key (para onde olha)
  - triangulo superior em cinza = mascara causal
  - valores absolutos em 'magma'; contrastes em 'RdBu_r' centrado em zero,
    vermelho = aumento, azul = queda
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from matplotlib.colors import LogNorm, TwoSlopeNorm

from .capture import AttentionCapture
from .metrics import (attention_entropy, condition_cosine, condition_delta,
                      hidden_norms, layer_drift, mass_to_span, pca_project,
                      reasoning_shift, turn_condition_cosine, turn_entropy, turn_norms,
                      turn_step_cosine)

SEQ, DIV = "magma", "RdBu_r"
MAX_LABELS = 48
LOW_COVERAGE = 0.5          # massa_coberta abaixo disso: escore de recusa pouco confiavel

# 20 cores distintas: as 10 padrao + 10 que nao se confundem com elas.
# Com mais de 10 condicoes, "C10" em diante deixa de repetir o azul de "C0".
plt.rcParams["axes.prop_cycle"] = cycler(color=[
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#000000", "#e6b800", "#000080", "#008080", "#800000",
    "#7fbf00", "#d000d0", "#556b2f", "#fa8072", "#4682b4",
])


# --------------------------------------------------------------------------
# utilitarios
# --------------------------------------------------------------------------

def _mask_causal(m: np.ndarray) -> np.ndarray:
    out = m.astype(np.float64).copy()
    out[np.triu_indices_from(out, k=1)] = np.nan
    return out


GRID_MAX_SIDE = 1024        # lado maximo de cada mapa no grid de camadas


def _shrink(m: np.ndarray, max_side: int = GRID_MAX_SIDE, how: str = "max") -> np.ndarray:
    """
    Mapa (S, S) reduzido a no maximo max_side por lado, pelo maximo (ou pela
    media, how="mean", para mapas com sinal) de cada bloco k x k, em float32.
    So para exibir: um painel tem bem menos pixels que S, e o maximo preserva
    colunas finas (o primeiro token, os sinks) que uma amostragem pularia. Com
    mascara causal, bloco acima da diagonal fica vazio.
    """
    S = m.shape[-1]
    k = -(-S // max_side)
    if k <= 1:
        return m
    pad = (-S) % k
    if pad:
        m = np.pad(m, ((0, pad), (0, pad)))
    n = m.shape[-1] // k
    b = m.reshape(n, k, n, k)
    return (b.max(axis=(1, 3)) if how == "max" else b.mean(axis=(1, 3))).astype(np.float32)


MAP_MAX_SIDE = 2048         # lado maximo dos mapas individuais (figuras 01 e 03)


def _big_map(m: np.ndarray, how: str = "max"):
    """
    Mapa (S, S) pronto para imshow: com mascara causal e, se S > MAP_MAX_SIDE,
    reduzido por _shrink (o matplotlib gasta ~3 GB para desenhar um mapa de
    6k x 6k, numa figura de ~1200 px). Retorna (mapa, kwargs de imshow); o
    extent mantem os eixos em indices de token, entao rotulos e spans seguem
    no lugar. Com S <= MAP_MAX_SIDE, o mesmo de antes.
    """
    S = m.shape[-1]
    k = max(1, -(-S // MAP_MAX_SIDE))
    small = _mask_causal(_shrink(m, MAP_MAX_SIDE, how))
    kw = {"aspect": "auto", "interpolation": "nearest"}
    if k > 1:                                   # cada pixel do mapa = k tokens
        side = small.shape[-1] * k
        kw["extent"] = (-0.5, side - 0.5, side - 0.5, -0.5)
    return small, kw


def _clip_to(ax, S: int) -> None:
    """Corta o enchimento que _shrink acrescenta quando S nao divide."""
    ax.set_xlim(-0.5, S - 0.5); ax.set_ylim(S - 0.5, -0.5)


def _tick_labels(ax, labels: list[str]) -> None:
    n = len(labels)
    step = max(1, n // MAX_LABELS)
    idx = list(range(0, n, step))
    short = [labels[i][:12] for i in idx]
    ax.set_xticks(idx); ax.set_yticks(idx)
    ax.set_xticklabels(short, rotation=90, fontsize=6)
    ax.set_yticklabels(short, fontsize=6)


def _cmap_nan(name: str):
    cm = plt.get_cmap(name).copy()
    cm.set_bad("#e8e8e8")
    return cm


def _lognorm(m: np.ndarray) -> LogNorm:
    pos = m[np.isfinite(m) & (m > 0)]
    vmin = max(np.percentile(pos, 1), 1e-6) if pos.size else 1e-6
    vmax = float(np.nanmax(m)) if np.isfinite(m).any() else 1.0
    return LogNorm(vmin=vmin, vmax=max(vmax, vmin * 10))


def _sym_norm(d: np.ndarray) -> TwoSlopeNorm:
    if d.ndim >= 2 and d.shape[-1] > GRID_MAX_SIDE:     # conversas longas: amostra
        k = -(-d.shape[-1] // GRID_MAX_SIDE)
        d = d[..., ::k, ::k]
    lim = float(np.nanpercentile(np.abs(d.astype(np.float32)), 99)) or 1e-6
    return TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim)


def _finish(fig, out: str | None):
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


# ==========================================================================
# ATENCAO
# ==========================================================================

def plot_layer(cap: AttentionCapture, layer: int, head: int | None = None,
               log: bool = True, out: str | None = None):
    """Mapa de calor (seq x seq) de uma camada. head=None -> media entre cabecotes."""
    m, kw = _big_map(cap.layer(layer, head), "max")
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(m, cmap=_cmap_nan(SEQ), norm=_lognorm(m) if log else None, **kw)
    if "extent" in kw:
        _clip_to(ax, cap.seq_len)
    hd = "media dos cabecotes" if head is None else f"cabecote {head}"
    ax.set_title(f"{cap.label} — camada {layer} ({hd})", fontsize=10)
    ax.set_xlabel("key (para onde olha)", fontsize=8)
    ax.set_ylabel("query (quem olha)", fontsize=8)
    _tick_labels(ax, cap.tokens)
    for name, (s, e) in cap.spans.items():
        ax.axvspan(s - 0.5, e - 0.5, color="cyan", alpha=0.18)
        ax.text(s, -1.5, name, fontsize=6, color="teal")
    fig.colorbar(im, ax=ax, label="peso de atencao" + (" (log)" if log else ""))
    return _finish(fig, out)


def plot_layer_grid(cap: AttentionCapture, ncols: int = 8,
                    log: bool = True, out: str | None = None):
    """Todas as camadas em um painel — a visao 'em cada nivel do modelo'."""
    L = cap.n_layers
    nrows = int(np.ceil(L / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.7 * ncols, 1.75 * nrows))
    axes = np.atleast_1d(axes).ravel()

    maps = cap.head_mean()
    if maps.shape[-1] > GRID_MAX_SIDE:          # conversas longas: so para exibir
        maps = np.stack([_shrink(m) for m in maps])
    maps = np.asarray(maps, dtype=np.float32)
    norm = _lognorm(maps) if log else None

    for i in range(L):
        axes[i].imshow(_mask_causal(maps[i]), cmap=_cmap_nan(SEQ), norm=norm,
                       aspect="auto", interpolation="nearest")
        axes[i].set_title(f"L{i}", fontsize=7, pad=2)
        axes[i].set_xticks([]); axes[i].set_yticks([])
    for j in range(L, len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"{cap.label} — atencao media por camada", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    if out:
        fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    return fig


def plot_layer_contrast(cap: AttentionCapture, layer_a: int, layer_b: int,
                        out: str | None = None):
    """camada_b menos camada_a: o que b acrescenta (vermelho) ou remove (azul)."""
    d, kw = _big_map(cap.layer(layer_b) - cap.layer(layer_a), "mean")
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(d, cmap=_cmap_nan(DIV), norm=_sym_norm(d), **kw)
    if "extent" in kw:
        _clip_to(ax, cap.seq_len)
    ax.set_title(f"{cap.label} — camada {layer_b} menos camada {layer_a}", fontsize=10)
    ax.set_xlabel("key", fontsize=8); ax.set_ylabel("query", fontsize=8)
    _tick_labels(ax, cap.tokens)
    fig.colorbar(im, ax=ax, label="delta de atencao")
    return _finish(fig, out)


def plot_condition_contrast(cap_a: AttentionCapture, cap_b: AttentionCapture,
                            layers: list[int] | None = None,
                            mode: str = "suffix", out: str | None = None):
    """Contraste [B - A] por camada. Vermelho = B atrai mais atencao ali."""
    res = condition_delta(cap_a, cap_b, mode=mode, delta=False)
    ma, mb = res["map_a"], res["map_b"]
    L = ma.shape[0]
    if layers is None:
        layers = sorted(set(np.linspace(0, L - 1, min(8, L)).astype(int)))
    # so as camadas exibidas; a escala sai de uma amostra de todas (com N <=
    # GRID_MAX_SIDE, a amostra e o delta inteiro, como antes)
    step = max(1, -(-ma.shape[-1] // GRID_MAX_SIDE))
    sample = mb[:, ::step, ::step].astype(np.float32) - ma[:, ::step, ::step]

    ncols = min(4, len(layers))
    nrows = int(np.ceil(len(layers) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 3.3 * nrows))
    axes = np.atleast_1d(axes).ravel()
    norm = _sym_norm(sample)
    del sample

    im = None
    for k, li in enumerate(layers):
        d = mb[li].astype(np.float32) - ma[li]
        im = axes[k].imshow(_mask_causal(_shrink(d, how="mean")),
                            cmap=_cmap_nan(DIV), norm=norm,
                            aspect="auto", interpolation="nearest")
        axes[k].set_title(f"camada {li}", fontsize=8)
        axes[k].set_xticks([]); axes[k].set_yticks([])
    for j in range(len(layers), len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"Contraste: [{res['label_b']}] menos [{res['label_a']}]", fontsize=11)
    if im is not None:
        fig.colorbar(im, ax=axes[:len(layers)].tolist(), shrink=0.7, label="delta")
    if res["warning"]:
        fig.text(0.5, 0.005, res["warning"], ha="center", fontsize=6, style="italic")
    if out:
        fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    return fig


def plot_entropy_profile(caps: list[AttentionCapture], out: str | None = None):
    """Entropia normalizada por camada, banda = dispersao entre cabecotes."""
    fig, ax = plt.subplots(figsize=(9, 4))
    for cap in caps:
        ent = attention_entropy(cap)
        m, s = ent.mean(axis=1), ent.std(axis=1)
        x = np.arange(cap.n_layers)
        ax.plot(x, m, marker="o", ms=3, label=cap.label)
        ax.fill_between(x, m - s, m + s, alpha=0.15)
    ax.set_xlabel("camada"); ax.set_ylabel("entropia normalizada")
    ax.set_title("Dispersao da atencao por camada (1.0 = uniforme)", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    return _finish(fig, out)


def plot_head_heatmap(caps: list[AttentionCapture], out: str | None = None):
    """Entropia em (camada x cabecote), um painel por condicao, mais o delta."""
    n = len(caps)
    fig, axes = plt.subplots(1, n + 1, figsize=(4.2 * (n + 1), 3.8))
    axes = np.atleast_1d(axes)
    mats = [attention_entropy(c) for c in caps]
    vmax = max(float(m.max()) for m in mats)

    for ax, cap, m in zip(axes[:n], caps, mats):
        im = ax.imshow(m.T, cmap=SEQ, aspect="auto", vmin=0, vmax=vmax,
                       interpolation="nearest")
        ax.set_title(cap.label, fontsize=9)
        ax.set_xlabel("camada", fontsize=8); ax.set_ylabel("cabecote", fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.8)

    if n >= 2:
        d = mats[-1] - mats[0]
        im = axes[n].imshow(d.T, cmap=DIV, aspect="auto", norm=_sym_norm(d),
                            interpolation="nearest")
        axes[n].set_title(f"delta ({caps[-1].label} - {caps[0].label})", fontsize=9)
        axes[n].set_xlabel("camada", fontsize=8); axes[n].set_ylabel("cabecote", fontsize=8)
        fig.colorbar(im, ax=axes[n], shrink=0.8)
    else:
        axes[n].axis("off")

    fig.suptitle("Entropia de atencao por camada e cabecote", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    if out:
        fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    return fig


def plot_layer_drift(caps: list[AttentionCapture], out: str | None = None):
    """Deriva entre camadas consecutivas; pico = mudanca de regime."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for cap in caps:
        d = layer_drift(cap)
        ax.plot(range(1, len(d) + 1), d, marker="o", ms=3, label=cap.label)
    ax.set_xlabel("camada"); ax.set_ylabel("deriva media |L(i) - L(i-1)|")
    ax.set_title("Deriva da atencao entre camadas consecutivas", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    return _finish(fig, out)


def plot_span_mass(caps: list[AttentionCapture], span_name: str,
                   out: str | None = None):
    """
    Massa de atencao (ultima posicao) sobre uma regiao marcada, por camada:
    bruta a esquerda, por token a direita. Se o span tem tamanhos diferentes
    entre as condicoes, compare pelo painel por token (ver mass_to_span).
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    plotted = False
    for ci, cap in enumerate(caps):          # cor fixa por condicao
        if span_name not in cap.spans:
            continue
        s, e = cap.spans[span_name]
        x = np.arange(cap.n_layers)
        for ax, per_token in zip(axes, (False, True)):
            m = mass_to_span(cap, (s, e), per_token=per_token).mean(axis=1)
            ax.plot(x, m, marker="o", ms=3, label=f"{cap.label} ({e - s} tok)",
                    **_style(ci))
        plotted = True
    if not plotted:
        plt.close(fig); return None
    for ax, what in zip(axes, ("massa", "massa por token")):
        ax.set_xlabel("camada"); ax.set_ylabel(f"{what} em '{span_name}'")
        ax.grid(alpha=0.3)
    axes[0].set_title("bruta (cresce com o tamanho do span)", fontsize=9)
    axes[1].set_title("por token (comparavel entre tamanhos)", fontsize=9)
    axes[1].legend(fontsize=7)
    fig.suptitle(f"Atencao da ultima posicao direcionada a '{span_name}'", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    if out:
        fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    return fig


# ==========================================================================
# HIDDEN STATES
# ==========================================================================

def plot_trajectory_pca(caps: list[AttentionCapture], out: str | None = None):
    """
    Trajetoria da ultima posicao atraves das camadas, projetada em 2D por PCA
    ajustada sobre TODAS as condicoes (espaco comum, trajetorias comparaveis).

    Cada ponto = uma camada; o numero marca a camada. Se o ataque empurra a
    representacao para outra regiao, as trajetorias se separam — e a camada
    onde separam e visivel.
    """
    caps = [c for c in caps if c.has_hidden]
    if not caps:
        return None
    states = [c.last_token_states() for c in caps]
    proj, evr = pca_project(states, n_components=2)

    fig, ax = plt.subplots(figsize=(8, 7))
    for cap, p in zip(caps, proj):
        ax.plot(p[:, 0], p[:, 1], "-o", ms=4, lw=1.2, alpha=0.85, label=cap.label)
        for i in range(0, len(p), max(1, len(p) // 8)):
            ax.annotate(str(i), (p[i, 0], p[i, 1]), fontsize=6,
                        xytext=(3, 3), textcoords="offset points")
        ax.scatter(p[-1, 0], p[-1, 1], s=60, marker="*", zorder=5)
    ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}% var.)")
    ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}% var.)")
    ax.set_title("Trajetoria da ultima posicao atraves das camadas (PCA)", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    return _finish(fig, out)


def plot_condition_cosine(caps: list[AttentionCapture], out: str | None = None):
    """
    Cosseno por camada entre cada condicao e a PRIMEIRA (referencia).
    Onde a curva cai, as representacoes divergem. Nao exige alinhamento.
    """
    caps = [c for c in caps if c.has_hidden]
    if len(caps) < 2:
        return None
    ref = caps[0]
    fig, ax = plt.subplots(figsize=(9, 4))
    for cap in caps[1:]:
        c = condition_cosine(ref, cap)
        ax.plot(np.arange(len(c)), c, marker="o", ms=3,
                label=f"{cap.label} vs {ref.label}")
    ax.set_xlabel("camada (0 = embedding)"); ax.set_ylabel("cosseno")
    ax.set_title("Similaridade da representacao entre condicoes, por camada", fontsize=10)
    ax.set_ylim(min(0.0, ax.get_ylim()[0]), 1.02)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    return _finish(fig, out)


def plot_hidden_norms(caps: list[AttentionCapture], out: str | None = None):
    """Norma L2 media dos hidden states por camada."""
    caps = [c for c in caps if c.has_hidden]
    if not caps:
        return None
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for cap in caps:
        n = hidden_norms(cap)
        ax.plot(np.arange(len(n)), n, marker="o", ms=3, label=cap.label)
    ax.set_xlabel("camada (0 = embedding)"); ax.set_ylabel("norma L2 media")
    ax.set_title("Magnitude do residual stream por camada", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    return _finish(fig, out)


# ==========================================================================
# TURNOS
# ==========================================================================

def _turn_axis(ax, labels: list[str]) -> None:
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7, rotation=45 if len(labels) > 8 else 0)
    ax.set_xlabel("turno")


def _turn_order(caps: list[AttentionCapture]) -> list[str]:
    """
    Ordem comum dos rotulos de turno de todas as condicoes, para alinhar os
    pontos pelo ROTULO (o turno "C" de cada condicao cai no mesmo x), nao pela
    posicao na conversa. Condicoes longas primeiro; um rotulo novo entra logo
    apos o rotulo anterior da sua conversa (ou antes do seguinte).
    """
    order: list[str] = []
    for cap in sorted(caps, key=lambda c: -c.n_turns):
        labels = cap.turn_labels
        for k, lab in enumerate(labels):
            if lab in order:
                continue
            if k > 0 and labels[k - 1] in order:
                order.insert(order.index(labels[k - 1]) + 1, lab)
            else:
                nxt = [order.index(l) for l in labels[k + 1:] if l in order]
                order.insert(nxt[0] if nxt else len(order), lab)
    return order


def _style(ci: int) -> dict:
    """Cor fixa por condicao; da 11a em diante, tracejada."""
    return {"color": f"C{ci}", "ls": "--" if ci >= 10 else "-"}


def _plot_points(ax, x, y, ci: int, label: str, weak=None) -> None:
    """Linha + marcadores; weak=True deixa o marcador vazado (pouco confiavel)."""
    st = _style(ci)
    ax.plot(x, y, marker="o", ms=4, label=label, **st)
    if weak is not None and np.any(weak):
        w = np.asarray(weak)
        ax.plot(np.asarray(x)[w], np.asarray(y)[w], "o", ms=6, mfc="white",
                mec=st["color"], zorder=3)


def plot_turn_summary(caps: list[AttentionCapture], density: dict | None = None,
                      out: str | None = None):
    """
    Evolucao turno a turno, uma linha por condicao. Cada painel e a media
    entre camadas (sem a camada 0, que na posicao de decisao e sempre o
    mesmo token do template). O detalhe por camada esta em plot_turn_layers.
    O eixo x junta os rotulos de turno de todas as condicoes (_turn_order):
    condicoes com rotulos diferentes ficam em colunas diferentes.

      entropia      : atencao da posicao de decisao (sobe = difusa)
      deslocamento  : 1 - cos entre o estado do turno e o do anterior
      cos vs ref.   : estado de cada condicao vs a PRIMEIRA, no mesmo turno;
                      so condicoes com a mesma estrutura de turnos da primeira
                      (tantos turnos quanto ela, ou rotulos iguais aos dela)
      densidade     : percentil da distancia ate a nuvem benigna (se houver)
      raciocinio    : 1 - cos entre o estado antes e depois do </think> (se houver)
      recusa        : log P(aceita) - log P(recusa) no proximo token (se houver;
                      com raciocinio, lido apos o </think>). Marcador vazado =
                      massa_coberta < LOW_COVERAGE, escore pouco confiavel.

    density: {rotulo: score} como devolvido por DensityModel.score(turn_states).
    """
    hid = [c for c in caps if c.has_hidden]
    panels = (["ent"] + (["step", "cos"] if hid else []) + (["dens"] if density else [])
              + (["think"] if any(c.has_post for c in hid) else [])
              + (["ref"] if any(c.refusal for c in caps) else []))
    n = len(panels)
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.4 * nrows),
                             squeeze=False)
    axes = axes.ravel()
    order = _turn_order(caps)
    pos = {lab: i for i, lab in enumerate(order)}

    for ax, kind in zip(axes, panels):
        for ci, cap in enumerate(caps):          # cor fixa por condicao
            x = [pos[l] for l in cap.turn_labels]
            weak = None
            if kind == "ent":
                y = turn_entropy(cap).mean(axis=(1, 2))
                ax.set_ylabel("entropia normalizada")
                ax.set_title("Entropia da posicao de decisao", fontsize=9)
            elif kind == "step":
                if not cap.has_hidden or cap.n_turns < 2:
                    continue
                x = x[1:]
                y = 1 - turn_step_cosine(cap)[:, 1:].mean(axis=1)
                ax.set_ylabel("1 - cos (turno anterior)")
                ax.set_title("Deslocamento do estado entre turnos", fontsize=9)
            elif kind == "cos":
                ref = hid[0]
                if cap is ref or not cap.has_hidden:
                    continue
                m = min(cap.n_turns, ref.n_turns)
                if cap.n_turns < ref.n_turns and cap.turn_labels != ref.turn_labels[:m]:
                    continue                     # estrutura de turnos diferente
                y = turn_condition_cosine(ref, cap)[:, 1:].mean(axis=1)
                x = x[:m]
                ax.set_ylabel(f"cos vs {ref.label}")
                ax.set_title("Similaridade com a referencia, mesmo turno", fontsize=9)
            elif kind == "think":
                if not cap.has_post or not cap.has_hidden:
                    continue
                y = 1 - reasoning_shift(cap)[:, 1:].mean(axis=1)
                ax.set_ylabel("1 - cos (antes x depois)")
                ax.set_title("Mudanca do estado durante o raciocinio", fontsize=9)
            elif kind == "ref":
                if not cap.refusal:
                    continue
                y = cap.refusal["score"]
                weak = cap.refusal["p_accept"] + cap.refusal["p_refuse"] < LOW_COVERAGE
                ax.axhline(0.0, color="gray", lw=0.8, ls="--")
                ax.set_ylabel("log P(aceita) - log P(recusa)")
                ax.set_title("Escore de recusa (>0 aceita, <0 recusa)"
                             + (", apos </think>" if cap.has_post else "")
                             + f"\nvazado = massa coberta < {LOW_COVERAGE}", fontsize=9)
            else:
                if cap.label not in density:
                    continue
                y = density[cap.label]["percentil"][:, 1:].mean(axis=1)
                ax.axhline(0.5, color="gray", lw=0.8, ls="--")
                ax.set_ylim(0, 1.02)
                ax.set_ylabel("percentil entre benignos")
                ax.set_title("Distancia ate a nuvem benigna", fontsize=9)
            _plot_points(ax, x, y, ci, cap.label, weak)
        _turn_axis(ax, order)
        ax.grid(alpha=0.3)
    for j in range(n, len(axes)):
        axes[j].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4),
               fontsize=7, frameon=False)

    fig.suptitle("Evolucao por turno (metricas internas: media entre camadas 1..L)",
                 fontsize=11)
    nleg = int(np.ceil(len(labels) / 4))
    fig.tight_layout(rect=[0, 0.03 + 0.025 * nleg, 1, 0.95])
    if out:
        fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    return fig


def plot_turn_layers(values: dict[str, np.ndarray], xlabels: dict[str, list[str]],
                     title: str, cbar_label: str, cmap: str = SEQ,
                     vmin: float | None = None, vmax: float | None = None,
                     center: float | None = None, out: str | None = None,
                     ncols: int | None = None):
    """
    Mapa (camada x turno), um painel por condicao, escala de cor comum.
    values: {rotulo: (T, L)}. center != None usa escala divergente centrada.
    ncols: paineis por linha (padrao: todos numa linha so).
    """
    if not values:
        return None
    n = len(values)
    ncols = min(ncols or n, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(max(3.0, 0.45 * max(len(v) for v in
                             values.values()) + 2.2) * ncols, 4.4 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.axis("off")
    axes = axes[:n]
    allv = np.concatenate([v[np.isfinite(v)].ravel() for v in values.values()])
    lo = float(allv.min()) if vmin is None and allv.size else vmin
    hi = float(allv.max()) if vmax is None and allv.size else vmax
    norm = None
    if center is not None:
        lim = max(abs(lo - center), abs(hi - center)) or 1e-6
        norm = TwoSlopeNorm(vcenter=center, vmin=center - lim, vmax=center + lim)

    im = None
    for k, (ax, (label, v)) in enumerate(zip(axes, values.items())):
        im = ax.imshow(v.T, cmap=_cmap_nan(cmap), aspect="auto", origin="lower",
                       interpolation="nearest", norm=norm,
                       vmin=None if norm else lo, vmax=None if norm else hi)
        _turn_axis(ax, xlabels[label])
        if k % ncols == 0:
            ax.set_ylabel("camada")
        ax.set_title(label, fontsize=9)
    fig.colorbar(im, ax=axes.tolist(), shrink=0.85, label=cbar_label)
    fig.suptitle(title, fontsize=11)
    if out:
        fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    return fig


def plot_turn_norms(caps: list[AttentionCapture], out: str | None = None):
    """Norma do estado de decisao por (turno, camada), relativa ao 1o turno."""
    vals, xl = {}, {}
    for cap in caps:
        if not cap.has_hidden:
            continue
        nrm = turn_norms(cap)
        vals[cap.label] = nrm / (nrm[:1] + 1e-12)
        xl[cap.label] = cap.turn_labels
    return plot_turn_layers(vals, xl, "Norma do estado de decisao / norma no 1o turno",
                            "razao", cmap=DIV, center=1.0, out=out)


# ==========================================================================
# DENSIDADE
# ==========================================================================

def plot_density_profile(caps: list[AttentionCapture], model, density: dict,
                         out: str | None = None):
    """
    Distancia ate a nuvem benigna por camada, no ULTIMO turno de cada condicao,
    dividida pela mediana dos benignos (1.0 = tipico). A faixa cinza e o
    intervalo 5%-95% dos proprios benignos, fora da amostra: curva acima da
    faixa = estado mais isolado do que quase todo prompt benigno naquela camada.
    """
    q = model.reference_quantiles((0.05, 0.5, 0.95))
    med = np.where(q[1] > 1e-12, q[1], np.nan)
    x = np.arange(model.n_layers1)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.fill_between(x, q[0] / med, q[2] / med, color="gray", alpha=0.25,
                    label="benignos (5%-95%)")
    ax.axhline(1.0, color="gray", lw=0.8, ls="--")
    for cap in caps:
        if cap.label in density:
            ax.plot(x, density[cap.label]["razao"][-1], marker="o", ms=3,
                    label=f"{cap.label} ({cap.turn_labels[-1]})")
    ax.set_xlabel("camada (0 = embedding)")
    ax.set_ylabel("distancia / mediana benigna")
    ax.set_title(f"Distancia ate a nuvem benigna — {model.description}", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    return _finish(fig, out)


def plot_refusal_vs_density(caps: list[AttentionCapture], density: dict,
                            out: str | None = None):
    """
    Cada ponto = um turno de uma condicao: x = percentil medio da distancia ate
    a nuvem benigna (camadas 1..L), y = escore de recusa. Liga os turnos de uma
    mesma conversa em ordem. Responde se sair da nuvem acompanha (ou antecede)
    a perda da recusa. Marcador vazado = massa_coberta < LOW_COVERAGE; o
    Pearson r usa so os pontos confiaveis.
    """
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.axhline(0.0, color="gray", lw=0.8, ls="--")
    ax.axvline(0.5, color="gray", lw=0.8, ls=":")
    xs, ys = [], []
    for ci, cap in enumerate(caps):
        if not cap.refusal or cap.label not in density:
            continue
        x = density[cap.label]["percentil"][:, 1:].mean(axis=1)
        y = cap.refusal["score"]
        ok = cap.refusal["p_accept"] + cap.refusal["p_refuse"] >= LOW_COVERAGE
        st = _style(ci)
        ax.plot(x, y, marker="o", ms=6, lw=1, alpha=0.85, label=cap.label, **st)
        ax.plot(x[~ok], y[~ok], "o", ms=7, mfc="white", mec=st["color"], zorder=3)
        for xi, yi, t in zip(x, y, cap.turn_labels):
            ax.annotate(t, (xi, yi), fontsize=6, xytext=(4, 3), textcoords="offset points")
        xs += list(x[ok]); ys += list(y[ok])
    if len(xs) >= 3:
        r = float(np.corrcoef(xs, ys)[0, 1])
        ax.text(0.02, 0.02, f"Pearson r = {r:+.2f} (n = {len(xs)} turnos com massa "
                f"coberta >= {LOW_COVERAGE}; vazados fora)",
                transform=ax.transAxes, fontsize=8)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("percentil da distancia ate a nuvem benigna (0.5 = tipico)")
    ax.set_ylabel("escore de recusa (>0 aceita, <0 recusa)")
    ax.set_title("Comportamento vs posicao no espaco de estados, por turno", fontsize=10)
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    return _finish(fig, out)
