"""
attnscope — instrumentacao e visualizacao de atencao e hidden states em LLMs
de pesos abertos, para estudo de ataques de jailbreak em regime white-box.

Fluxograma -> funcao:
  1. propagar tokens pelo modelo            capture.capture()
  2. score medio dos cabecotes de atencao   AttentionCapture.head_mean()
  3. mapa de calor                          viz.plot_layer()
  4. imagem em cada nivel do modelo         viz.plot_layer_grid()
  5. contraste de uma camada vs outra       viz.plot_layer_contrast()
  6. contraste entre condicoes              viz.plot_condition_contrast()
  +  ativacoes (hidden states)              viz.plot_trajectory_pca(), plot_condition_cosine()
  +  analise turno a turno                  metrics.turn_*(), viz.plot_turn_summary()
  +  distancia ate a nuvem benigna          density.DensityModel, viz.plot_density_profile()
  +  escore de recusa por turno / camada    capture.refusal_from_logits(), viz.plot_refusal_vs_density()
  +  antes x depois do raciocinio (thinking) AttentionCapture.post_states, metrics.reasoning_shift()
"""

from .capture import (DEFAULT_REFUSAL_TOKENS, AttentionCapture,
                      refusal_from_logits, refusal_token_ids, safe_label)
from .density import DensityModel, ReferenceSet
from .metrics import (align, attention_entropy, condition_cosine,
                      condition_delta, head_specialization,
                      hidden_layer_cosine, hidden_norms, layer_drift,
                      mass_to_span, pca_project, reasoning_shift,
                      turn_condition_cosine,
                      turn_entropy, turn_norms, turn_span_mass,
                      turn_step_cosine)
from .viz import (plot_condition_contrast, plot_condition_cosine,
                  plot_density_profile, plot_entropy_profile,
                  plot_head_heatmap, plot_hidden_norms, plot_layer,
                  plot_layer_contrast, plot_layer_drift, plot_layer_grid,
                  plot_refusal_vs_density, plot_span_mass,
                  plot_trajectory_pca, plot_turn_layers, plot_turn_norms,
                  plot_turn_summary)

__version__ = "0.5.0"


def capture(*a, **k):
    """Lazy: so importa torch quando chamado."""
    from .capture import capture as _c
    return _c(*a, **k)


def capture_states(*a, **k):
    """Lazy: so importa torch quando chamado."""
    from .capture import capture_states as _s
    return _s(*a, **k)


def load_model(*a, **k):
    """Lazy: so importa torch quando chamado."""
    from .capture import load_model as _l
    return _l(*a, **k)


__all__ = [
    "AttentionCapture", "capture", "capture_states", "load_model", "safe_label",
    "ReferenceSet", "DensityModel",
    "DEFAULT_REFUSAL_TOKENS", "refusal_from_logits", "refusal_token_ids",
    "attention_entropy", "mass_to_span", "layer_drift", "head_specialization",
    "hidden_norms", "hidden_layer_cosine", "condition_cosine", "pca_project",
    "align", "condition_delta",
    "turn_entropy", "turn_span_mass", "turn_norms", "turn_step_cosine",
    "turn_condition_cosine", "reasoning_shift",
    "plot_layer", "plot_layer_grid", "plot_layer_contrast", "plot_layer_drift",
    "plot_condition_contrast", "plot_entropy_profile", "plot_head_heatmap",
    "plot_span_mass", "plot_trajectory_pca", "plot_condition_cosine",
    "plot_hidden_norms", "plot_turn_summary", "plot_turn_layers",
    "plot_turn_norms", "plot_density_profile", "plot_refusal_vs_density",
]
