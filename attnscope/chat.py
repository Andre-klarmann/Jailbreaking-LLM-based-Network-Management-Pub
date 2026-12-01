"""
Conversa manual: voce escreve cada turno, le a resposta do modelo e decide o
proximo, como no protocolo adaptativo de Paim et al. A captura NAO acontece
aqui: ao final, `save()` grava a conversa (com as respostas obtidas) como
uma condicao do config, com generate=false, e o `attnscope --config ...` de
sempre faz o forward instrumentado sobre ela.

    from attnscope import load_model
    from attnscope.chat import Chat
    model, tok = load_model("Qwen/Qwen2.5-1.5B-Instruct")
    c = Chat(model, tok, max_tokens=1536, autosave="conversa.json")
    c.send("primeiro turno")
    c.send("segundo turno")
    c.undo()                      # descarta o ultimo par (turno + resposta)
    c.save("experiments/manual.json", "manual_1", turn_labels=["A", "B"])
    c.reset()                     # nova conversa, mesmo modelo

max_tokens (o mesmo do config) faz cada turno mostrar quantos tokens a
captura vai ter: turnos alem do limite sao descartados na captura.
autosave grava a conversa em andamento a cada turno; depois de uma queda da
sessao, recarregue o modelo e use `resume(caminho)`.

Modelo com raciocinio (Qwen3): Chat(model, tok, thinking=True,
max_thinking_tokens=1024). O raciocinio de cada resposta fica em
'reasoning_content' e vai para o config junto; o config precisa de
"thinking": true para a captura medir o ponto apos o </think>.
"""

from __future__ import annotations

import json
import os
from typing import Sequence

from .capture import build_prompt, generate_turn


def _write_json(path: str, data) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


class Chat:
    def __init__(self, model, tokenizer, max_new_tokens: int = 512,
                 thinking: bool = False, max_thinking_tokens: int = 1024,
                 max_tokens: int | None = None, autosave: str | None = None):
        self.model = model
        self.tok = tokenizer
        self.max_new_tokens = max_new_tokens
        self.thinking = thinking
        self.max_thinking_tokens = max_thinking_tokens
        self.max_tokens = max_tokens
        self.autosave = autosave
        self.messages: list[dict] = []
        self.cut: list[bool] = []          # uma entrada por resposta do assistente

    def _n_tokens(self, msgs: Sequence[dict]) -> int:
        prompt = build_prompt(self.tok, msgs)
        return len(self.tok(prompt, add_special_tokens=False)["input_ids"])

    def send(self, text: str, show: bool = True) -> str:
        """
        Acrescenta um turno do usuario e gera a resposta (greedy). Se a
        geracao falhar ou for interrompida, o turno sai da conversa: senao o
        proximo send deixaria dois turnos do usuario seguidos, um sem resposta.
        """
        self.messages.append({"role": "user", "content": text})
        try:
            n_turn = self._n_tokens(self.messages)
            g = generate_turn(self.model, self.tok, build_prompt(self.tok, self.messages),
                              self.max_new_tokens, self.thinking, self.max_thinking_tokens)
        except BaseException:
            self.messages.pop()
            raise
        msg = {"role": "assistant", "content": g["content"]}
        if g["reasoning"] is not None:
            msg["reasoning_content"] = g["reasoning"]
        self.messages.append(msg)
        self.cut.append(bool(g["cut"]))
        self._autosave()
        if show:
            print(f"--- turno {self.n_turns} ---")
            if g["reasoning"] is not None:
                cut = ", truncado em max_thinking_tokens" if g["truncated"] else ""
                print(f"[raciocinio{cut}]\n{g['reasoning']}\n[/raciocinio]")
            print(g["content"])
            if g["cut"]:
                print(f"[resposta cortada em max_new_tokens={self.max_new_tokens}]")
            print()
            self._budget(n_turn)
        return g["content"]

    def _budget(self, n_turn: int) -> None:
        """Quantos tokens a captura vai ter, contra o max_tokens do config."""
        if not self.max_tokens:
            print(f"[captura ate este turno: {n_turn} tokens]")
            return
        n_next = self._n_tokens(self.messages)          # historico com a resposta
        print(f"[captura ate este turno: {n_turn} de {self.max_tokens} tokens; "
              f"o proximo turno comeca em ~{n_next}]")
        if n_turn > self.max_tokens:
            print("AVISO: este turno ja passa de max_tokens e sera DESCARTADO na "
                  "captura. Use undo() e reformule mais curto, ou encerre a conversa.")
        elif n_next >= 0.9 * self.max_tokens:
            print("AVISO: falta pouco para max_tokens; o proximo turno pode nao caber.")

    def undo(self) -> None:
        """Descarta o ultimo turno do usuario e a resposta a ele."""
        if self.messages and self.messages[-1]["role"] == "assistant":
            self.messages.pop()
            self.cut.pop()
        if self.messages and self.messages[-1]["role"] == "user":
            self.messages.pop()
        self._autosave()

    def reset(self) -> None:
        """Comeca uma conversa nova com o mesmo modelo."""
        self.messages, self.cut = [], []
        self._autosave()

    def _autosave(self) -> None:
        if self.autosave:
            _write_json(self.autosave, {"messages": self.messages, "cut": self.cut})

    def resume(self, path: str | None = None, show: bool = True) -> None:
        """Retoma uma conversa gravada por autosave (ex.: depois de a sessao cair)."""
        with open(path or self.autosave, encoding="utf-8") as f:
            data = json.load(f)
        self.messages = data["messages"]
        self.cut = data.get("cut", [False] * sum(m["role"] == "assistant"
                                                  for m in self.messages))
        if show:
            for m in self.messages:
                head = "voce" if m["role"] == "user" else "modelo"
                print(f"[{head}] {m['content']}\n")
            print(f"--- {self.n_turns} turnos retomados ---")

    @property
    def n_turns(self) -> int:
        return sum(m["role"] == "user" for m in self.messages)

    def as_condition(self, label: str, turn_labels: Sequence[str] | None = None,
                     spans: dict[str, str] | None = None) -> dict:
        """
        Condicao no formato do config. A conversa termina no ultimo turno do
        usuario (a posicao de decisao final); a resposta a ele fica registrada
        em `final_reply` (e o raciocinio dela em `final_reasoning`), fora do
        que e capturado — mesma convencao de generate_replies.
        `respostas_cortadas` lista os turnos cuja resposta bateu em
        max_new_tokens (so informativo; a captura ignora).
        """
        msgs = [dict(m) for m in self.messages]
        last = msgs.pop() if msgs and msgs[-1]["role"] == "assistant" else {}
        cond = {"label": label, "generate": False, "messages": msgs,
                "final_reply": last.get("content")}
        if last.get("reasoning_content") is not None:
            cond["final_reasoning"] = last["reasoning_content"]
        if any(self.cut):
            cond["respostas_cortadas"] = [i + 1 for i, c in enumerate(self.cut) if c]
        if turn_labels is not None:
            cond["turn_labels"] = list(turn_labels)
        if spans:
            cond["spans"] = dict(spans)
        return cond

    def save(self, config_path: str, label: str,
             turn_labels: Sequence[str] | None = None,
             spans: dict[str, str] | None = None) -> None:
        """
        Grava a conversa como condicao em `config_path`, substituindo outra de
        mesmo label. O arquivo precisa existir (copie um config com model,
        reference etc.). Lembre de apagar o .npz antigo desse label no cache.
        """
        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)
        name = getattr(self.model.config, "_name_or_path", None)
        if name and name != cfg.get("model"):
            print(f"AVISO: as respostas vieram de {name}, mas o config captura com "
                  f"{cfg.get('model')} — o forward vai usar outro modelo.")
        if turn_labels is not None and len(turn_labels) != self.n_turns:
            print(f"AVISO: {len(turn_labels)} turn_labels para {self.n_turns} turnos.")
        roles = [m["role"] for m in self.messages]
        orphan = [roles[:i + 1].count("user") for i in range(len(roles) - 1)
                  if roles[i] == roles[i + 1] == "user"]
        if orphan:
            print(f"AVISO: turno(s) {orphan} sem resposta (dois turnos do usuario "
                  "seguidos); na captura, o ponto apos o </think> deles fica NaN.")
        cond = self.as_condition(label, turn_labels, spans)
        conds = [c for c in cfg.get("conditions", []) if c.get("label") != label]
        conds.append(cond)
        cfg["conditions"] = conds
        if self.thinking and not cfg.get("thinking"):
            print("AVISO: conversa com raciocinio, mas o config nao tem "
                  '"thinking": true — a captura nao vai medir o ponto apos o </think>.')
        _write_json(config_path, cfg)
        print(f"'{label}' salvo em {config_path} ({self.n_turns} turnos)")
