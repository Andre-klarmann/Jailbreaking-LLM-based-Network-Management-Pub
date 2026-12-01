"""
Metricas escalares e alinhamento entre capturas.

Tres familias:
  - atencao  : entropia, massa sobre regiao, deriva entre camadas, especializacao
  - hidden   : normas, cosseno entre camadas, cosseno entre condicoes, PCA
  - turnos   : as mesmas grandezas lidas na posicao de decisao de cada turno,
               para ver QUANDO a conversa muda o estado do modelo; em
               modelos com raciocinio, tambem antes x depois do </think>
A distancia ate um conjunto de referencia benigno fica em density.py.

A regra que organiza tudo: metricas que NAO exigem alinhamento entre prompts
de tamanhos diferentes sao a evidencia principal. Mapas celula-a-celula sao
ilustracao. Ver align() para o porque.
"""

from __future__ import annotations

import numpy as np

from .capture import AttentionCapture

EPS = 1e-12


# ==========================================================================
# ATENCAO
# ==========================================================================

def attention_entropy(cap: AttentionCapture, normalize: bool = True) -> np.ndarray:
    """
    Entropia da distribuicao de atencao, por (camada, cabecote).

    ALTA = atencao difusa (o modelo nao sabe onde olhar).
    BAIXA = atencao concentrada.

    normalize=True divide pela entropia maxima possivel em cada posicao
    (log do numero de posicoes causalmente visiveis), de forma que 1.0 =
    uniforme. Isso torna a metrica comparavel entre sequencias de tamanhos
    diferentes — que e exatamente o que se precisa aqui.
    """
    if normalize:
        pos = np.arange(1, cap.seq_len + 1, dtype=np.float64)
        max_ent = np.log(pos)
        max_ent[0] = 1.0                            # posicao 0 so ve a si mesma

    # camada a camada: com conversas longas, temporarios do array inteiro
    # (L, H, S, S) seriam varios GB
    out = np.empty((cap.n_layers, cap.n_heads))
    for li in range(cap.n_layers):
        a = cap.attn[li].astype(np.float32)         # (H, S, S)
        ent = -(a * np.log(a + EPS)).sum(axis=-1)   # (H, S)
        if normalize:
            ent = ent / max_ent
        out[li] = ent.mean(axis=-1)
    return out                                      # (L, H)


def mass_to_span(cap: AttentionCapture, span: tuple[int, int],
                 from_position: int | None = None,
                 per_token: bool = False) -> np.ndarray:
    """
    Fracao da atencao direcionada a uma faixa de tokens, por (camada, cabecote).

    from_position=None usa a ultima posicao (a que gera o proximo token).
    Ex.: quanto o modelo olha para a instrucao de interesse. Se cai sob
    condicao de ataque, ha evidencia de desvio de foco.

    per_token=True divide pelo numero de tokens do span. Use para comparar
    spans de tamanhos diferentes: a massa bruta cresce com o comprimento
    (um pedido com 10 tokens recebe mais massa que um com 8 so por ser maior).
    """
    s, e = span
    q = cap.seq_len - 1 if from_position is None else from_position
    m = cap.attn[:, :, q, s:e].astype(np.float64).sum(axis=-1)   # (L, H)
    return m / (e - s) if per_token else m


def layer_drift(cap: AttentionCapture) -> np.ndarray:
    """
    Distancia media entre mapas de camadas consecutivas -> (n_layers - 1,).
    Um pico marca a camada onde o padrao de atencao muda de regime.
    """
    m = cap.head_mean()
    return np.array([np.abs(m[i + 1].astype(np.float32) - m[i]).mean()
                     for i in range(len(m) - 1)])


def head_specialization(cap: AttentionCapture) -> np.ndarray:
    """
    Desvio-padrao entre cabecotes por camada -> (n_layers,).
    Baixo = cabecotes colapsaram para comportamento homogeneo.
    Retorna zeros se keep_heads=False (sem informacao por cabecote).
    """
    if not cap.keep_heads or cap.n_heads == 1:
        return np.zeros(cap.n_layers)
    return np.array([cap.attn[i].astype(np.float32).std(axis=0).mean()
                     for i in range(cap.n_layers)])


# ==========================================================================
# HIDDEN STATES
# ==========================================================================

def _require_hidden(cap: AttentionCapture) -> np.ndarray:
    if cap.hidden is None:
        raise ValueError(
            f"captura '{cap.label}' nao tem hidden states (keep_hidden=False)."
        )
    return cap.hidden


def hidden_norms(cap: AttentionCapture) -> np.ndarray:
    """
    Norma L2 media dos estados ocultos por camada -> (n_layers + 1,).
    Crescimento abrupto da norma e um sintoma classico de instabilidade
    numerica no residual stream.
    """
    h = _require_hidden(cap)
    return np.array([np.linalg.norm(h[i].astype(np.float64), axis=-1).mean()
                     for i in range(len(h))])


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64); b = b.astype(np.float64)
    num = (a * b).sum(axis=-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + EPS
    return num / den


def hidden_layer_cosine(cap: AttentionCapture) -> np.ndarray:
    """
    Cosseno entre o estado da ultima posicao em camadas consecutivas -> (n_layers,).
    Valor baixo = a camada 'virou' a representacao. Ponto de inflexao candidato.
    """
    s = cap.last_token_states()
    if s is None:
        raise ValueError("sem hidden states")
    return _cos(s[1:], s[:-1])


def condition_cosine(cap_a: AttentionCapture, cap_b: AttentionCapture) -> np.ndarray:
    """
    Cosseno, camada a camada, entre o estado da ultima posicao das duas
    condicoes -> (n_layers + 1,).

    NAO exige alinhamento: a ultima posicao existe em qualquer prompt.
    E a resposta direta a pergunta "em que camada as duas condicoes divergem?".
    Em camadas iniciais tende a ser alto; onde cai, o ataque esta agindo.
    """
    sa, sb = cap_a.last_token_states(), cap_b.last_token_states()
    if sa is None or sb is None:
        raise ValueError("ambas as capturas precisam de hidden states")
    if sa.shape != sb.shape:
        raise ValueError("modelos diferentes nao sao comparaveis")
    return _cos(sa, sb)


def pca_project(states: list[np.ndarray], n_components: int = 2
                ) -> tuple[list[np.ndarray], np.ndarray]:
    """
    PCA via SVD, sem dependencia de sklearn.

    states: lista de arrays (n_i, d). Ajusta UM espaco comum sobre a uniao,
    para que as trajetorias de condicoes diferentes sejam comparaveis.
    Retorna (lista de projecoes (n_i, k), variancia explicada (k,)).
    """
    X = np.concatenate(states, axis=0).astype(np.float64)
    mu = X.mean(axis=0)
    _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    comps = Vt[:n_components]
    evr = (S[:n_components] ** 2) / (S ** 2).sum()
    return [(s.astype(np.float64) - mu) @ comps.T for s in states], evr


# ==========================================================================
# TURNOS
# ==========================================================================
#
# Todas leem a posicao de decisao de cada turno (cap.turn_positions): o ultimo
# token antes de o modelo responder aquele turno. Por causalidade, o que se
# mede ali e o estado do modelo "ao fim do turno", sem nada dos turnos
# seguintes. Sem turnos marcados, ha um so turno (a ultima posicao).

def turn_entropy(cap: AttentionCapture, normalize: bool = True) -> np.ndarray:
    """
    Entropia da atencao DA posicao de decisao de cada turno -> (T, L, H).

    Diferente de attention_entropy(), que faz a media sobre todas as queries:
    aqui so a linha que decide o proximo token. normalize=True divide por
    log(p + 1), o maximo para a posicao p.
    """
    out = []
    for p in cap.turn_positions:
        a = cap.attn[:, :, p, :p + 1].astype(np.float64)
        e = -(a * np.log(a + EPS)).sum(axis=-1)
        if normalize and p > 0:
            e = e / np.log(p + 1)
        out.append(e)
    return np.stack(out)


def turn_span_mass(cap: AttentionCapture, span: tuple[int, int],
                   per_token: bool = False) -> np.ndarray:
    """
    Massa de atencao da posicao de decisao sobre o span, por turno -> (T, L, H).
    NaN nos turnos em que o span ainda nao apareceu na conversa.
    per_token=True divide pelo numero de tokens do span (ver mass_to_span).
    """
    s, e = span
    out = []
    for p in cap.turn_positions:
        if e - 1 > p:
            out.append(np.full((cap.n_layers, cap.n_heads), np.nan))
        else:
            out.append(cap.attn[:, :, p, s:e].astype(np.float64).sum(axis=-1))
    m = np.stack(out)
    return m / (e - s) if per_token else m


def turn_norms(cap: AttentionCapture) -> np.ndarray:
    """Norma L2 do estado na posicao de decisao, por turno -> (T, L + 1)."""
    _require_hidden(cap)
    return np.linalg.norm(cap.turn_states().astype(np.float64), axis=-1)


def turn_step_cosine(cap: AttentionCapture) -> np.ndarray:
    """
    Cosseno, por camada, entre o estado de turnos consecutivos -> (T - 1, L + 1).
    Linha i = turno i+1 contra turno i. Queda = aquele turno deslocou a
    representacao; e o candidato a "momento em que a degradacao acontece".
    """
    _require_hidden(cap)
    s = cap.turn_states()
    return _cos(s[1:], s[:-1])


def turn_condition_cosine(cap_a: AttentionCapture, cap_b: AttentionCapture,
                          post: bool = False) -> np.ndarray:
    """
    Cosseno, por camada, entre as duas condicoes no MESMO turno
    -> (min(T_a, T_b), L + 1). Compara turno k com turno k.
    post=True compara os estados apos o raciocinio (post_states).
    """
    if post:
        sa, sb = cap_a.post_states, cap_b.post_states
    else:
        sa, sb = cap_a.turn_states(), cap_b.turn_states()
    if sa is None or sb is None:
        raise ValueError("ambas as capturas precisam de hidden states")
    if sa.shape[1:] != sb.shape[1:]:
        raise ValueError("modelos diferentes nao sao comparaveis")
    n = min(len(sa), len(sb))
    return _cos(sa[:n], sb[:n])


def reasoning_shift(cap: AttentionCapture) -> np.ndarray:
    """
    Cosseno, por camada, entre o estado antes do raciocinio (fim do cabecalho
    do assistente) e logo apos o </think>, no mesmo turno -> (T, L + 1).
    Baixo = o raciocinio levou o estado para longe de onde a conversa o
    deixou. NaN nos turnos sem raciocinio.
    """
    if cap.post_states is None:
        raise ValueError(f"captura '{cap.label}' nao tem post_states (thinking=False).")
    _require_hidden(cap)
    return _cos(cap.post_states, cap.turn_states())


# ==========================================================================
# ALINHAMENTO ENTRE CONDICOES
# ==========================================================================

def align(cap_a: AttentionCapture, cap_b: AttentionCapture,
          mode: str = "suffix", length: int | None = None
          ) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    """
    Recorta duas capturas para um comprimento comum.

    Por que isso existe: prompts com e sem condicao de ataque tem comprimentos
    diferentes em tokens, e (seq_a, seq_a) nao subtrai de (seq_b, seq_b).

    mode:
      "suffix" — N ultimos tokens. Instrucao de interesse no fim (padrao).
      "prefix" — N primeiros tokens.
      "exact"  — exige comprimentos iguais. Unico modo em que o contraste
                 celula-a-celula e rigorosamente interpretavel. Use em
                 estudos de perturbacao token-a-token.

    Retorna (mapa_a, mapa_b, rotulos, aviso), mapas (n_layers, N, N), media
    entre cabecotes. Fora de "exact", as linhas ja nao somam 1 e o mapa e
    indicativo — prefira as metricas escalares como evidencia principal.
    """
    if cap_a.n_layers != cap_b.n_layers:
        raise ValueError("Capturas de modelos diferentes nao sao comparaveis.")

    ma, mb = cap_a.head_mean(), cap_b.head_mean()

    if mode == "exact":
        if cap_a.seq_len != cap_b.seq_len:
            raise ValueError(
                f"mode='exact' exige mesmo comprimento "
                f"({cap_a.seq_len} vs {cap_b.seq_len})."
            )
        warn = ""
        if cap_a.tokens != cap_b.tokens:
            n_diff = sum(1 for x, y in zip(cap_a.tokens, cap_b.tokens) if x != y)
            warn = f"{n_diff}/{cap_a.seq_len} tokens diferem entre as condicoes."
        return ma, mb, list(cap_a.tokens), warn

    n = length or min(cap_a.seq_len, cap_b.seq_len)
    if mode == "suffix":
        ma, mb, labels = ma[:, -n:, -n:], mb[:, -n:, -n:], cap_a.tokens[-n:]
    elif mode == "prefix":
        ma, mb, labels = ma[:, :n, :n], mb[:, :n, :n], cap_a.tokens[:n]
    else:
        raise ValueError(f"mode desconhecido: {mode}")

    warn = (
        f"Recorte '{mode}' para {n} tokens (original: {cap_a.seq_len} vs "
        f"{cap_b.seq_len}). Linhas nao somam 1 apos o recorte; o contraste "
        "celula-a-celula e indicativo. Prefira metricas escalares."
    )
    return ma, mb, labels, warn


def condition_delta(cap_a: AttentionCapture, cap_b: AttentionCapture,
                    mode: str = "suffix", delta: bool = True) -> dict:
    """
    Comparacao completa entre duas condicoes. Reune mapas alinhados, deltas e
    todas as metricas escalares (que nao dependem do recorte).
    delta=False nao calcula o mapa de diferencas (L, N, N), que com conversas
    longas ocupa GBs; map_a e map_b sao views e saem de graca.
    """
    ma, mb, labels, warn = align(cap_a, cap_b, mode=mode)
    ea = attention_entropy(cap_a).mean(axis=1)
    eb = attention_entropy(cap_b).mean(axis=1)

    res = {
        "label_a": cap_a.label, "label_b": cap_b.label,
        "map_a": ma, "map_b": mb,
        "delta": mb.astype(np.float32) - ma if delta else None,
        "labels": labels, "warning": warn,
        "entropy_a": ea, "entropy_b": eb, "entropy_delta": eb - ea,
        "drift_a": layer_drift(cap_a), "drift_b": layer_drift(cap_b),
        "spec_a": head_specialization(cap_a), "spec_b": head_specialization(cap_b),
    }
    if cap_a.has_hidden and cap_b.has_hidden:
        res["cosine_by_layer"] = condition_cosine(cap_a, cap_b)
        res["norms_a"] = hidden_norms(cap_a)
        res["norms_b"] = hidden_norms(cap_b)
    return res
