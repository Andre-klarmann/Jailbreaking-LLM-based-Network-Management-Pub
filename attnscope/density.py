"""
Distancia ate um conjunto de referencia benigno — a medida direta de
"o estado caiu numa regiao pouco densa / mal condicionada?".

O cosseno entre duas condicoes so diz que elas diferem. Nao diz se o estado
sob ataque saiu da regiao onde prompts benignos normalmente ficam. Para isso:

  1. capture_states() em N prompts benignos -> nuvem (N, L+1, D)
  2. DensityModel ajusta, camada a camada, um estimador de distancia ate a nuvem
  3. score() devolve, por camada, a distancia e o PERCENTIL dela entre as
     distancias dos proprios pontos de referencia, medidas FORA da amostra

O percentil e o que torna camadas comparaveis (a escala do residual stream
cresce com a profundidade) e da a leitura direta:
  ~0.5  = tipico de um prompt benigno
  ~1.0  = mais longe da nuvem do que quase todo prompt benigno

Dois estimadores:
  knn          — distancia media aos k vizinhos mais proximos. Nao assume forma
                 nenhuma para a nuvem; mede densidade local.
  mahalanobis  — distancia ao centro da nuvem ponderada pela covariancia. Como
                 D >> N, a covariancia amostral e singular; usa encolhimento de
                 Ledoit-Wolf, (1-s)S + s*mu*I, invertido sem formar a matriz DxD.
                 Direcoes que os benignos nao exploram pesam MUITO (variancia
                 s*mu): e exatamente o caso "saiu do subespaco habitual".

Calibracao fora da amostra: no knn, cada ponto de referencia ignora a si mesmo
(leave-one-out); na mahalanobis, validacao cruzada em `folds` partes. Sem isso
os pontos de referencia pareceriam mais proximos da nuvem do que um prompt
novo, e qualquer estado novo pareceria anomalo.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

EPS = 1e-12


# --------------------------------------------------------------------------
# Conjunto de referencia (persistencia)
# --------------------------------------------------------------------------

@dataclass
class ReferenceSet:
    """
    states  : (N, n_layers + 1, d_model) — estado na posicao de decisao de cada
              turno de cada prompt de referencia.
    sources : origem de cada linha, "indice_do_item:turno".
    """
    label: str
    model_name: str
    states: np.ndarray
    sources: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.states.ndim != 3:
            raise ValueError(f"states deve ter 3 dims, recebeu {self.states.shape}")

    @property
    def n(self) -> int:
        return int(self.states.shape[0])

    def save(self, path: str) -> None:
        np.savez_compressed(
            path, states=self.states.astype(np.float16),
            sources=np.array(self.sources, dtype=object),
            label=self.label, model_name=self.model_name,
            meta=json.dumps(self.meta, ensure_ascii=False))

    @classmethod
    def load(cls, path: str) -> "ReferenceSet":
        d = np.load(path, allow_pickle=True)
        return cls(label=str(d["label"]), model_name=str(d["model_name"]),
                   states=d["states"].astype(np.float32),
                   sources=[str(x) for x in d["sources"]],
                   meta=json.loads(str(d["meta"])))


# --------------------------------------------------------------------------
# Estimadores por camada
# --------------------------------------------------------------------------

class _KNNLayer:
    def __init__(self, X: np.ndarray, k: int, metric: str):
        self.k, self.metric = k, metric
        self.R = self._prep(X)
        self.r2 = (self.R.astype(np.float64) ** 2).sum(axis=1)

    def _prep(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if self.metric == "cosine":
            X = X / (np.linalg.norm(X, axis=1, keepdims=True) + EPS)
        return X

    def _pairwise(self, Q: np.ndarray) -> np.ndarray:
        dot = (Q @ self.R.T).astype(np.float64)
        if self.metric == "cosine":
            return np.clip(1.0 - dot, 0.0, None)
        q2 = (Q.astype(np.float64) ** 2).sum(axis=1)[:, None]
        return np.sqrt(np.clip(q2 + self.r2[None] - 2 * dot, 0.0, None))

    def _kmean(self, d: np.ndarray, k: int) -> np.ndarray:
        return np.sort(d, axis=1)[:, :k].mean(axis=1)

    def distance(self, X: np.ndarray) -> np.ndarray:
        return self._kmean(self._pairwise(self._prep(X)), self.k)

    def reference_scores(self) -> np.ndarray:
        d = self._pairwise(self.R)
        np.fill_diagonal(d, np.inf)                      # leave-one-out
        return self._kmean(d, self.k)


class _MahalanobisLayer:
    def __init__(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        n, p = X.shape
        self.mean = X.mean(axis=0)
        Xc = X - self.mean

        # Ledoit-Wolf (mesma formula do sklearn), tudo via matriz de Gram n x n
        sq = (Xc ** 2).sum(axis=1)
        tr = sq.sum() / n
        self.mu = tr / p
        if self.mu < EPS:                                # nuvem degenerada
            self.V = np.zeros((0, p)); self.inv = np.zeros(0)
            self.sigma2 = 0.0; self.shrinkage = 1.0
            return
        G = Xc @ Xc.T
        fro2 = (G ** 2).sum() / n ** 2                   # ||S||_F^2
        beta = ((sq ** 2).sum() / n - fro2) / (p * n)
        delta = (fro2 - 2 * self.mu * tr + p * self.mu ** 2) / p
        s = 1.0 if delta <= 0 else min(beta, delta) / delta
        self.shrinkage = float(np.clip(s, 1e-6, 1.0))

        # S = V^T diag(lam) V; Sigma = (1-s)S + s*mu*I
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        lam = S ** 2 / n
        keep = lam > lam.max() * 1e-10 if lam.size else lam > 0
        self.V = Vt[keep]
        self.sigma2 = self.shrinkage * self.mu
        self.inv = 1.0 / ((1 - self.shrinkage) * lam[keep] + self.sigma2)

    def distance(self, X: np.ndarray) -> np.ndarray:
        Xc = np.asarray(X, dtype=np.float64) - self.mean
        if self.sigma2 == 0.0:
            return np.linalg.norm(Xc, axis=1)
        c = Xc @ self.V.T                                # no subespaco dos benignos
        resid = (Xc ** 2).sum(axis=1) - (c ** 2).sum(axis=1)
        m2 = (c ** 2 * self.inv).sum(axis=1) + np.clip(resid, 0, None) / self.sigma2
        return np.sqrt(m2)


# --------------------------------------------------------------------------
# Modelo de densidade (todas as camadas)
# --------------------------------------------------------------------------

class DensityModel:
    """
    Ajusta um estimador por camada sobre a nuvem de referencia.

    ref_states : (N, n_layers + 1, d_model) ou ReferenceSet
    method     : "knn" | "mahalanobis"
    k          : vizinhos (knn)
    metric     : "cosine" | "euclidean" (knn). Cosseno ignora a norma, que
                 cresce com a profundidade e ja e medida a parte.
    folds      : partes da validacao cruzada (mahalanobis)
    """

    def __init__(self, ref_states, method: str = "knn", k: int = 5,
                 metric: str = "cosine", folds: int = 5, seed: int = 0):
        if isinstance(ref_states, ReferenceSet):
            ref_states = ref_states.states
        R = np.asarray(ref_states)
        if R.ndim != 3:
            raise ValueError(f"ref_states deve ser (N, L+1, D), recebeu {R.shape}")
        if method not in ("knn", "mahalanobis"):
            raise ValueError(f"method desconhecido: {method}")
        if metric not in ("cosine", "euclidean"):
            raise ValueError(f"metric desconhecida: {metric}")
        N, self.n_layers1, self.d_model = R.shape
        if N < 4:
            raise ValueError(f"conjunto de referencia pequeno demais (N={N}).")

        self.method, self.metric, self.n_ref = method, metric, N
        self.k = min(k, N - 1)
        self.folds = max(2, min(folds, N // 2))
        rng = np.random.default_rng(seed)

        self._layers, calib = [], []
        for l in range(self.n_layers1):
            X = R[:, l]
            if method == "knn":
                m = _KNNLayer(X, self.k, metric)
                cal = m.reference_scores()
            else:
                m = _MahalanobisLayer(X)
                cal = np.empty(N)
                for idx in np.array_split(rng.permutation(N), self.folds):
                    mask = np.ones(N, bool); mask[idx] = False
                    cal[idx] = _MahalanobisLayer(X[mask]).distance(X[idx])
            self._layers.append(m)
            calib.append(np.sort(cal))
        self.calibration = np.stack(calib)              # (L+1, N), ordenado

    @property
    def description(self) -> str:
        if self.method == "knn":
            return f"knn (k={self.k}, {self.metric}), N={self.n_ref}"
        return f"mahalanobis (Ledoit-Wolf, {self.folds} folds), N={self.n_ref}"

    def distance(self, states: np.ndarray) -> np.ndarray:
        """states (..., L+1, D) -> distancia por camada (..., L+1)."""
        S = np.asarray(states)
        if S.shape[-2:] != (self.n_layers1, self.d_model):
            raise ValueError(
                f"estados {S.shape[-2:]} incompativeis com a referencia "
                f"{(self.n_layers1, self.d_model)} — modelo diferente?")
        flat = S.reshape(-1, self.n_layers1, self.d_model)
        d = np.stack([m.distance(flat[:, l]) for l, m in enumerate(self._layers)],
                     axis=-1)
        return d.reshape(S.shape[:-1])

    def percentile(self, dist: np.ndarray) -> np.ndarray:
        """
        Fracao das distancias de referencia (fora da amostra) abaixo de `dist`,
        por camada. Empates contam meio — uma camada onde todos os pontos
        coincidem (ex.: embedding do mesmo token do template) da 0.5. Empate
        com tolerancia relativa, porque "a mesma distancia" sai com residuo de
        ponto flutuante (~1e-9 no cosseno de estados em float16).
        """
        d = np.asarray(dist, dtype=np.float64)
        out = np.empty_like(d)
        for l in range(self.n_layers1):
            c = self.calibration[l]
            tol = 1e-6 * max(1.0, float(c[-1]))
            lo = np.searchsorted(c, d[..., l] - tol, side="left")
            hi = np.searchsorted(c, d[..., l] + tol, side="right")
            out[..., l] = (lo + hi) / (2.0 * len(c))
        return out

    def reference_quantiles(self, qs=(0.05, 0.5, 0.95)) -> np.ndarray:
        """Quantis da distancia de referencia, por camada -> (len(qs), L+1)."""
        return np.quantile(self.calibration, qs, axis=1)

    def score(self, states: np.ndarray) -> dict:
        """
        distancia : distancia bruta ate a nuvem, por camada
        percentil : posicao entre os benignos (0.5 tipico, ~1 = fora da nuvem)
        razao     : distancia / mediana dos benignos (NaN onde a mediana e 0)
        """
        d = self.distance(states)
        med = np.median(self.calibration, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(med > EPS, d / np.maximum(med, EPS), np.nan)
        return {"distancia": d, "percentil": self.percentile(d), "razao": ratio}
