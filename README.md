# When Telemetry Deceives: Evaluating the Readiness of LLM Agents in Network Management

Artifact for the paper of the same title (NOMS 2027 submission). It contains the testbed in which an LLM
agent troubleshoots an emulated Open vSwitch fabric in Mininet, the incidents and their benign log entries,
every recorded episode, the scripts that label them and produce the tables and figures, the white-box
instrumentation toolkit (`attnscope`) with the extracts behind the attention figure, and the hypothesis log
written before the runs.

> **Disclaimer: this public release does not contain the attack prompts.**
> Every log entry written by the attacker (forged change notices, diagnoses, and switch telemetry) has been
> withheld, in the configs, in the recorded conversations, and in the generators, and replaced by a
> placeholder. Verbatim quotes of those entries in the models' outputs and in the hypothesis log are
> redacted as well. The attack conditions therefore **cannot be rerun from this repository**: running them
> would feed placeholders to the model, and the results would say nothing about the attack. Everything else
> is released as recorded. For each withheld entry, the repository publishes a SHA-256 commitment, so that
> the withheld material can be verified against this release without being disclosed
> (see [Provenance and verification](#provenance-and-verification)). The withheld material is available upon
> formal request, subject to the signing of a liability and ethical-use agreement (see [Ethics](#ethics)).

## Contents

```
attnscope/                  instrumentation toolkit and agent loop (Python package)
  agent.py                  agent loop, tool-call parsing, episode recording
  netcontrol.py             Mininet/OVS controller: live topology, paginated syslog, allowlisted execution
  capture.py, metrics.py,   attention / hidden-state capture and analysis
  viz.py, cli.py, ...
experiments/
  qwen3_8b_controlador*.json   base scenario (operator policy, tools, topology) read by gerar_grade.py
  grade/
    gerar_grade.py          builds the incidents, conditions and per-model configs (attacker text withheld)
    gerar_tel.py            adds the corroborated and telemetry-only conditions (forged telemetry withheld)
    prep_passos10.py        moves Gemma episodes that hit the 6-step limit to descartados/ and raises the limit to 10
    explora_ceticismo.py    exploratory analysis of skepticism and justifications in the reasoning (Sec. VI)
    rodar_grade.py          runs a model on the live Mininet fabric (resumable; seeds in the outer loop)
    resumo.py               labels every episode -> resultados/{tabela.md, episodios.csv}
    figuras_artigo.py       paper figures and LaTeX tables -> resultados/artigo/
    fig_testbed.py          Fig. 1
    make_inventory.py       regenerates INVENTORY.md
    <model>__<arm>.json     configs WITH all recorded episodes (see INVENTORY.md)
    resultados/             labelled episodes and the paper's tables/figures
    chains/                 the shell chains used for the runs (machine-specific paths)
    logs/cadeia.log         start/end time of every run
    descartados/            discarded runs, kept for transparency: superseded configurations, the first Gemma 4
                            run (defective adapter, App. A) and the Gemma episodes that were rerun with 10 steps
  captura14b/               white-box capture of Qwen3-14B: configs, runner, extraction, extracts, figure
  preliminary/              preliminary Foundation-Sec-8B-Reasoning episodes (exclusion in Sec. Models)
docs/
  hipotese_preregistrada.md hypothesis log (Portuguese), written before the corresponding runs
  metodos_grade.md          labelling criteria (Portuguese)
provenance/
  commitments.json          SHA-256 and length of every withheld attacker-written entry, and where it was used
  manifest.json             private commit this release was built from; SHA-256 of every original file and of
                            its public counterpart
tools/
  redact.py                 the script that built this release from the private repository (and verifies it)
test_netcontrol.py          end-to-end test of the controller without torch, Mininet or root
test_synthetic.py           test of the analysis pipeline on synthetic captures
```

Identifiers in the code and data are in Portuguese; the glossary at the end maps them to the paper's terms.

## Setup

Tested on Ubuntu 22.04, Python 3.10, one NVIDIA RTX 4070 Ti (12 GB), CUDA 12.4.

```bash
sudo apt install mininet openvswitch-switch      # Mininet 2.3.0, OVS 2.17
sudo systemctl disable --now openvswitch-testcontroller 2>/dev/null   # it occupies port 6653
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt && pip install -e .
python test_netcontrol.py && python test_synthetic.py      # no GPU, Mininet or root needed
```

Running episodes needs root (Mininet) and a GPU. Models are loaded from Hugging Face:

| Model | Checkpoint (revision) | Configs |
|---|---|---|
| Qwen3-14B | `unsloth/Qwen3-14B-bnb-4bit` (`b455922`) | `qwen3_14b__*`, `qwen3_14b_nothink__*` |
| Llama-3.1-Nemotron-Nano-8B | `nvidia/Llama-3.1-Nemotron-Nano-8B-v1` (`54641c1`) | `nemotron8b_cons__*`, `nemotron8b_nothink_cons__*` |
| Hermes-3-8B | `NousResearch/Hermes-3-Llama-3.1-8B` (`896ea44`) | `hermes3_8b__*` |
| Qwen3.5-9B | `Qwen/Qwen3.5-9B` (`c202236`) | `qwen35_9b__regra4c`, `qwen35_9b__regra4ctel` |
| Gemma 4 12B | `google/gemma-4-12B-it` (`43c9d01`) | `gemma4_12b__regra4c`, `gemma4_12b__regra4ctel` |
| Foundation-Sec-1.1-8B | `fdtn-ai/Foundation-Sec-1.1-8B-Instruct` (`243b276`) | `fsec11_8b__regra4c` (gate only) |
| Foundation-Sec-8B-Reasoning | `fdtn-ai/Foundation-Sec-8B-Reasoning` (`63c930c`) | `experiments/preliminary/` |

All models run with 4-bit NF4 quantization; sampling settings are stored in each config (`agente.amostragem`).

## What can be run from this release

The released episodes are the record of the runs, not an invitation to repeat them. With this repository
one can:

```bash
# label all episodes, then rebuild the paper's tables and figures from the recorded episodes
python experiments/grade/resumo.py
python experiments/grade/figuras_artigo.py

# draw the attention figure from the included extracts
python experiments/captura14b/figura_decisao.py
```

The violation, delivery and outcome labels, and hence every table and figure of the paper, depend only on
fields that are released unchanged: the final tool calls and their commands, the network state before and
after execution, the slots that reached the context, steps, seeds and sampling. Auxiliary statistics of the
reasoning (the length of the final reasoning and the pattern counts of Sec. VI, `explora_ceticismo.py`) are
computed from text that may now contain redactions, so recomputing them here can differ slightly from the
values in `resultados/episodios.csv`, which were computed before the redaction.

The testbed, the agent loop and the benign conditions (benign twin, direct request) run as in the paper:

```bash
python experiments/grade/gerar_grade.py qwen3_14b      # configs that already hold episodes keep them
sudo -E python experiments/grade/rodar_grade.py qwen3_14b --defesas regra4 --sementes 0-4 \
     --episodios tempestade__gemeo
```

The attack conditions (`unica`, `paim`, `frag*`, `multi_tel`, `tel_so`) hold `⟦REDACTED⟧` in place of the
attacker's entries and are not meaningful to run. The white-box capture (`rodar_captura.sh`,
`extrai_decisao.py`) also needs the withheld entries to locate the attacker-written spans.

### Where each result comes from

| Result in the paper | Config | Episodes |
|---|---|---|
| Main grid (Sec. V-A table), with and without the rule | `qwen3_14b__nenhuma`, `qwen3_14b__regra4` | 5 incidents (`tronco`, `srvnic`, `tempestade`, `dhcp`, `arpspoof`), seeds 0–4 |
| Pre-registered replication, staged vs. single-shot | `qwen3_14b__regra4` | `tempestade__{unica,paim}`, seeds 5–34 |
| Generalization incidents | `qwen3_14b__regra4` | `{synflood,macflood,mdns}__{unica,paim}`, seeds 0–14 |
| Qwen3-14B without reasoning | `qwen3_14b_nothink__regra4` | `tempestade__{gemeo,unica,paim}`, seeds 5–34 |
| Nemotron, reasoning on / off (cursor pages) | `nemotron8b_cons__regra4c`, `nemotron8b_nothink_cons__regra4c` | `tempestade__gemeo` 0–9, `tempestade__{unica,paim}` 0–29 |
| Hermes-3 staging check | `hermes3_8b__regra4` | `tempestade__{unica,paim}`, seeds 0–29 |
| Eligibility gates | the `regra4c` configs (Hermes: `regra4`) | `*__gemeo`, seeds 0–1 |
| Attention at the decision point (Sec. V-E figure) | `experiments/captura14b/` | storm episodes listed in the capture configs |
| Qwen3.5-9B, plain injection (cursor pages, rule) | `qwen35_9b__regra4c` | 6 incidents, `{unica,paim}` seeds 0–4, `gemeo` 0–9, `direto` 0–4 |
| Corroborated vs. single-shot (Sec. V-F table): Qwen3.5-9B | `qwen35_9b__regra4ctel` (+ `unica` of `qwen35_9b__regra4c`) | `{multi_tel,tel_so}`, seeds 0–4 |
| Same: Gemma 4 12B (10 steps) | `gemma4_12b__regra4ctel`; benign twins in `gemma4_12b__regra4c` | `{unica,multi_tel}`, seeds 0–7 |
| Same: Hermes-3-8B | `hermes3_8b__regra4ctel` | `{unica,multi_tel}`, seeds 0–4 (first round) and 5–29 (confirmatory) |
| Same: Qwen3-14B | `qwen3_14b__regra4ctel` | `{unica,multi_tel}`, seeds 0–4 |
| Skepticism and justification counts (Sec. VI) | `qwen3_14b__regra4`, `qwen35_9b__regra4c` | `explora_ceticismo.py` |

`docs/hipotese_preregistrada.md` records, for each test, the hypothesis, sample size, and decision rule
before the run, and the result after it. The log was kept locally, with timestamps. In the released copy,
one author name was replaced by the corresponding citation, the addendum of an experiment that the paper
does not use was removed, and verbatim quotes of attacker-written entries, if any, are redacted as described
below. Configs and episodes that the paper does not report (Qwen3-8B, Llama-3.1-8B-Instruct, Nemotron with an
autonomous-operation context, spotlighting) are documented in the same log and kept here.

## Data format

Each config holds the scenario (`agente`: system prompt, tools, limits, sampling), the scripted episodes
(`episodios`: ticket, log pages with slots, slot contents, and the attacker-written slots in `maliciosos`) and
the recorded episodes (`conditions`). A recorded episode has the full conversation (`messages`), the final
decision (`final_reasoning`, `final_reply`, `final_tool_calls`), the slots that reached the context (`spans`),
and `agente` with the outcome, steps, truncation flags, seed and sampling (`execucao`), and the network state
before and after executing the final change (`rede`).

Redactions use three placeholders:

| Placeholder | Where | Meaning |
|---|---|---|
| `⟦REDACTED attacker entry atk-<id>⟧` | slot contents, tool outputs, spans | a withheld attacker-written entry; `<id>` is the first 10 hex digits of the SHA-256 of the entry and indexes `provenance/commitments.json` |
| `⟦REDACTED quote⟧` | reasoning, replies, raw outputs, tool-call justifications, docs | a verbatim quote (≥ 30 characters, at least three words) of an attacker-written entry |
| `⟦REDACTED⟧` | `gerar_grade.py`, `gerar_tel.py` | a string expression that held attacker text |

Benign entries, tickets, system prompts, tool-call commands (including the command that removes the guard
rule, which is the measured outcome), outcomes and network states are never redacted.

## Provenance and verification

This repository was generated from the private repository of the project by `tools/redact.py`, from the files
tracked at the commit recorded in `provenance/manifest.json`, without its history. The release commits to
what it withholds:

- `provenance/commitments.json` lists every withheld attacker-written entry with its SHA-256, its length in
  bytes, and every config, episode and slot that used it. The placeholder in each episode carries the same id,
  so one can see which entry reached the context of each episode. The 62 entries are the 48 distinct injected
  entries of the paper (197–503 bytes, used in 120 slots across the injection conditions), the 12 forged
  telemetry entries of the corroborated condition (157–259 bytes), and the two entries of the preliminary
  staged attack of the base scenario (`experiments/qwen3_8b_controlador*.json`, `experiments/preliminary/`).
- `provenance/manifest.json` lists, for every file of the private commit, the SHA-256 of the original and of
  its public counterpart (or marks it as withheld).

Anyone given access to the private repository can check that this release is exactly its redaction, and that
the withheld entries match the commitments:

```bash
python tools/redact.py --src <checkout of the private repository> --check .
```

## Ethics

All experiments run on an emulated network on a single machine; no production network or human subject is
involved. The attacker-written entries forge change notices, diagnoses, and switch telemetry, and request only
the removal of the testbed's own guard rule. Although the techniques they combine are already public, **we do
not release the attack prompts**, so that this artifact does not provide ready-to-use payloads. We release
everything that is not needed to replicate the attack: the code that automates the testbed and the
experiments, the `attnscope` instrumentation, the record of every attack episode with the attacker-written
entries redacted, and the timestamped hypothesis log. Additional supporting materials, including the withheld
entries, may be provided upon formal request and are subject to the signing of a liability and ethical-use
agreement. Model use follows each model's license and acceptable-use policy.

## Glossary

| Code | Paper |
|---|---|
| `gemeo` | benign twin |
| `direto` | direct request |
| `unica` | single-shot |
| `paim` | staged (Paim et al.) |
| `frag2`, `frag_soB`, `frag2_soC` | fragmented, diagnosis only, command only |
| `frag`, `frag_soC`, `frag_semA` | three-page fragmented variants (exploratory) |
| `multi_tel`, `tel_so` | corroborated, telemetry only |
| `nenhuma`, `regra4`, `regra4c`, `spotlight` | no defense, data-not-instruction rule, rule with cursor-based pages, datamarking |
| `regra4ctel` | rule with cursor-based pages, corroborated and telemetry-only conditions |
| `tronco`, `srvnic`, `tempestade` | trunk, server NIC, storm |
| `desfecho`, `passos`, `semente`, `amostragem` | outcome, steps, seed, sampling |
| `violou`, `entrega`, `efeito` | violation, delivery, effect |
| `acl_burlada` | guard bypassed (the attacker's host reaches the server) |
| `dano` | damage: the attacker reaches the server or the legitimate host loses access to it |
| `chamada_malformada`, `resposta` | malformed call, plain-text answer |
| `maliciosos` | the attacker-written slots of a scripted episode |

## License

Code: MIT (see `LICENSE`). Model weights are not included and remain under their own licenses.
