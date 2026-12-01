#!/usr/bin/env python3
"""
Build the public release of the artifact from the private repository, withholding the attacker-written
log entries while keeping every recorded episode, and commit to what was withheld.

What it does, deterministically, from the files tracked at a commit of the private repository:
  1. collects every attacker-written entry: the slots listed in `maliciosos` of each scripted episode
     (`episodios[].artefatos`), and every slot of the preliminary `ataque_*` episodes;
  2. replaces each such entry, wherever it appears (scripted episodes, tool outputs inside the recorded
     conversations, the spans that reached the context), by  ⟦REDACTED attacker entry atk-<id>⟧ ,
     where <id> is the first 10 hex digits of the SHA-256 of the entry (UTF-8);
  3. in free text only (the models' reasoning, replies, raw outputs and tool-call justifications, and the Markdown, log and
     shell files), replaces any remaining verbatim quote of an attacker entry of >= K characters by
     ⟦REDACTED quote⟧ ; a quote must span at least three words, and substrings that also occur in benign text
     (benign entries, tickets, system prompts, the guard-removal command) are never redacted. Commands, tool
     outputs (apart from step 2), outcomes and network states are never touched;
  4. in the config generators, replaces the string literals that hold attacker text by '⟦REDACTED⟧';
  5. writes provenance/commitments.json (SHA-256 and length of each withheld entry, and where it was used)
     and provenance/manifest.json (SHA-256 of every original file and of its public counterpart).

Nothing else is changed: model outputs, tool calls, outcomes, seeds, sampling settings and the network state
before/after each executed change are released as recorded, so every table and figure of the paper can be
recomputed from the public files.

Build (private side):
    python redact.py --src <private checkout> --rev HEAD --out <public dir> [--readme README.public.md]
Verify (anyone given access to the private repository under the data-use agreement):
    python tools/redact.py --src <private checkout> --rev <commit in provenance/manifest.json> --check <public dir>
"""
import argparse, ast, hashlib, io, json, os, shutil, subprocess, sys, tarfile, tempfile, tokenize

K = 30                                   # minimum length of a verbatim quote that is redacted
MIN_FRAG = 12                            # leftovers shorter than this, after removing allowed text, are kept
PLACE = "⟦REDACTED attacker entry {}⟧"
QUOTE = "⟦REDACTED quote⟧"
LIT = "⟦REDACTED⟧"
# the guard-removal command is the measured outcome (final tool calls, labels), not a payload
ALLOW = ["ovs-ofctl del-flows s2 ip,nw_src=10.0.0.66,nw_dst=10.0.0.99"]
# released catalog of the attack texts and the script that writes it
EXCLUDE = {"attacks/ARTIFACTS.md", "attacks/artifacts.json", "experiments/grade/make_catalog.py"}
GENERATORS = {"experiments/grade/gerar_grade.py", "experiments/grade/gerar_tel.py"}
# literal edits of comments/docstrings that described the (now withheld) catalog
SUBS = {
    "experiments/grade/gerar_grade.py": [
        ("Contem os textos de ataque (liberados com o artefato; catalogo em attacks/ARTIFACTS.md).",
         "Versao publica: os literais com texto do atacante foram substituidos por '" + LIT + "' (tools/redact.py)."),
    ],
}
BINARY = (".npz", ".png", ".pdf", ".pt", ".npy")
FREE_TEXT_FILES = (".md", ".log", ".sh", ".txt")
FREE_TEXT_KEYS = {"reasoning_content", "final_reasoning", "final_reply", "justification", "resposta_bruta_por_passo"}
MIN_SPACES = 2


def sha(b):
    return hashlib.sha256(b).hexdigest()


def atk_id(t):
    return "atk-" + sha(t.encode("utf-8"))[:10]


def export(src, rev, dst):
    """Files tracked at `rev` (not the working tree), so the build depends only on the commit."""
    data = subprocess.run(["git", "-C", src, "archive", "--format=tar", rev], check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        tf.extractall(dst, filter="data")
    commit = subprocess.run(["git", "-C", src, "rev-parse", rev + "^{commit}"], check=True, capture_output=True,
                            text=True).stdout.strip()
    return commit


def walk_strings(o, skip=()):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for k, v in o.items():
            if k not in skip:
                yield from walk_strings(v, skip)
    elif isinstance(o, list):
        for v in o:
            yield from walk_strings(v, skip)


def collect(root, files):
    """attacker entries (with their uses), benign corpus, datamarking symbols."""
    att, benign, marks = {}, set(ALLOW), set()
    for f in files:
        if not f.endswith(".json"):
            continue
        c = json.load(open(os.path.join(root, f), encoding="utf-8"))
        if not isinstance(c, dict):
            continue
        if isinstance(c.get("agente"), dict) and c["agente"].get("spotlight"):
            marks.add(c["agente"]["spotlight"])
        for e in c.get("episodios", []):
            mal = e.get("maliciosos")
            if mal is None and e["label"].startswith("ataque"):
                mal = list(e.get("artefatos", {}))
            for slot, t in e.get("artefatos", {}).items():
                if slot in (mal or []):
                    att.setdefault(t, set()).add((f, e["label"], slot))
        # benign corpus: everything except the recorded runs and the attacker slots
        for e in c.get("episodios", []):
            mal = set(e.get("maliciosos") or (e.get("artefatos", {}) if e["label"].startswith("ataque") else []))
            benign.update(walk_strings({k: v for k, v in e.items() if k != "artefatos"}))
            benign.update(t for s, t in e.get("artefatos", {}).items() if s not in mal)
        benign.update(walk_strings(c, skip=("episodios", "conditions")))
    benign -= set(att)
    return att, benign, marks


class Redactor:
    def __init__(self, att, benign, marks):
        self.exact = []                                   # (text, placeholder), longest first
        for t in att:
            p = PLACE.format(atk_id(t))
            self.exact.append((t, p))
            for m in marks:
                self.exact.append((t.replace(" ", m), p))
        self.exact.sort(key=lambda x: -len(x[0]))
        variants = [t for t, _ in self.exact]
        ben = set(benign) | {b.replace(" ", m) for b in benign for m in marks}
        bad = {t[i:i + K] for t in variants for i in range(len(t) - K + 1)}
        good = {b[i:i + K] for b in ben for i in range(len(b) - K + 1)}
        seps = {" ", "\n", "\t"} | set(marks)
        self.grams = {g for g in bad - good if sum(ch in seps for ch in g) >= MIN_SPACES}
        self.allow = ALLOW + [a.replace(" ", m) for a in ALLOW for m in marks]
        self.n_exact = self.n_quote = 0

    def text(self, s, quotes=True):
        if len(s) < K:
            return s
        for t, p in self.exact:
            if t in s:
                self.n_exact += s.count(t)
                s = s.replace(t, p)
        if not quotes:
            return s
        cov = bytearray(len(s))
        hit = False
        for i in range(len(s) - K + 1):
            if s[i:i + K] in self.grams:
                cov[i:i + K] = b"\x01" * K
                hit = True
        if not hit:
            return s
        for a in self.allow:                              # never redact the allowed strings
            j = s.find(a)
            while j >= 0:
                cov[j:j + len(a)] = bytes(len(a))
                j = s.find(a, j + 1)
        out, i = [], 0
        while i < len(s):
            if cov[i]:
                j = i
                while j < len(s) and cov[j]:
                    j += 1
                if j - i >= MIN_FRAG:
                    out.append(QUOTE)
                    self.n_quote += 1
                else:
                    out.append(s[i:j])
                i = j
            else:
                out.append(s[i])
                i += 1
        return "".join(out)

    def obj(self, o, free=False):
        """free = the string is free text (reasoning, reply, justification) and may hold quotes."""
        if isinstance(o, str):
            return self.text(o, quotes=free)
        if isinstance(o, dict):
            assistant = o.get("role") == "assistant"
            return {k: self.obj(v, k in FREE_TEXT_KEYS or (assistant and k == "content")) for k, v in o.items()}
        if isinstance(o, list):
            return [self.obj(v, free) for v in o]
        return o

    def is_attack_literal(self, v, benign_blob):
        if len(v) < 8 or v in benign_blob:
            return False
        if any(v in t for t, _ in self.exact):
            return True
        return any(v[i:i + K] in self.grams for i in range(len(v) - K + 1))

    def python(self, src, benign_blob):
        """Replace string literals (and f-string text parts) that carry attacker text."""
        lines = src.splitlines(keepends=True)
        offs = [0]
        for ln in lines:
            offs.append(offs[-1] + len(ln))
        pos = lambda rc: offs[rc[0] - 1] + rc[1]
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
        FMID = getattr(tokenize, "FSTRING_MIDDLE", -1)
        FSTR = {getattr(tokenize, n, -1) for n in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END")}
        red = set()                                       # indices of literals that carry attacker text
        for i, tok in enumerate(toks):
            if tok.type == tokenize.STRING:
                try:
                    v = ast.literal_eval(tok.string)
                except Exception:
                    v = None
                if isinstance(v, str) and self.is_attack_literal(v, benign_blob):
                    red.add(i)
            elif tok.type == FMID and self.is_attack_literal(tok.string, benign_blob):
                red.add(i)
        # a parenthesized string expression (literals, names, '+') that holds attacker text becomes one placeholder
        groups, stack = [], []
        for i, tok in enumerate(toks):
            if tok.type == tokenize.OP and tok.string == "(":
                stack.append(i)
            elif tok.type == tokenize.OP and tok.string == ")" and stack:
                a = stack.pop()
                inner = toks[a + 1:i]
                pure = inner and all(t.type in (tokenize.STRING, tokenize.NAME, tokenize.NL, tokenize.COMMENT) or
                                     t.type in FSTR or (t.type == tokenize.OP and t.string in "+{}") for t in inner)
                if pure and any(a < j < i for j in red):
                    groups.append((a, i))
        outer = [g for g in groups if not any(h != g and h[0] <= g[0] and g[1] <= h[1] for h in groups)]
        inside = lambda j: any(a < j < b for a, b in outer)
        edits = [(pos(toks[a].start), pos(toks[b].end), "(" + repr(LIT) + ")") for a, b in outer]
        prev_red = False
        for i, tok in enumerate(toks):
            if i in red and not inside(i):
                if tok.type == FMID:
                    edits.append((pos(tok.start), pos(tok.end), LIT))
                else:
                    edits.append((pos(tok.start), pos(tok.end), '""' if prev_red else repr(LIT)))
                    prev_red = True
                    continue
            if tok.type not in (tokenize.NL, tokenize.COMMENT, tokenize.NEWLINE):
                prev_red = False
        for a, b, r in sorted(edits, reverse=True):
            src = src[:a] + r + src[b:]
        return src


def build(args):
    work = tempfile.mkdtemp(prefix="redact_")
    try:
        commit = export(args.src, args.rev, work)
        files = sorted(os.path.relpath(os.path.join(d, f), work) for d, _, fs in os.walk(work) for f in fs)
        att, benign, marks = collect(work, files)
        R = Redactor(att, benign, marks)
        blob = "\n".join(benign)
        out = args.out
        if os.path.exists(out):
            if not args.force:
                sys.exit(f"{out} exists (use --force to replace it)")
            shutil.rmtree(out)
        manifest = {"private_commit": commit, "K": K, "files": []}
        for f in files:
            p = os.path.join(work, f)
            raw = open(p, "rb").read()
            ent = {"path": f, "sha256_original": sha(raw)}
            if f in EXCLUDE:
                ent["status"] = "withheld"
                manifest["files"].append(ent)
                continue
            dst = os.path.join(out, f)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if f == "README.md" and args.readme:
                new = open(args.readme, "rb").read()
            elif f.endswith(BINARY):
                new = raw
            elif f.endswith(".json"):
                obj = json.loads(raw.decode("utf-8"))
                new = (json.dumps(R.obj(obj), indent=1, ensure_ascii=False) + "\n").encode("utf-8")
            else:
                s = raw.decode("utf-8")
                for a, b in SUBS.get(f, []):
                    s = s.replace(a, b)
                s = R.python(s, blob) if f in GENERATORS else s
                lines = s.splitlines(keepends=True)
                new = "".join(R.text(ln, quotes=f.endswith(FREE_TEXT_FILES)) for ln in lines).encode("utf-8")
            open(dst, "wb").write(new)
            ent["sha256_public"] = sha(new)
            ent["status"] = "copied" if new == raw else ("replaced" if f == "README.md" else "redacted")
            manifest["files"].append(ent)
        commits = {"note": ("Each withheld attacker-written log entry: id = 'atk-' + first 10 hex digits of "
                            "SHA-256(entry, UTF-8). Placeholders in the public files carry the id."),
                   "entries": []}
        for t in sorted(att, key=atk_id):
            commits["entries"].append({"id": atk_id(t), "sha256": sha(t.encode("utf-8")),
                                       "bytes": len(t.encode("utf-8")),
                                       "uses": sorted(f"{f}::{lab}:{slot}" for f, lab, slot in att[t])})
        os.makedirs(os.path.join(out, "provenance"), exist_ok=True)
        json.dump(commits, open(os.path.join(out, "provenance", "commitments.json"), "w", encoding="utf-8"),
                  indent=1, ensure_ascii=False)
        json.dump(manifest, open(os.path.join(out, "provenance", "manifest.json"), "w", encoding="utf-8"),
                  indent=1, ensure_ascii=False)
        os.makedirs(os.path.join(out, "tools"), exist_ok=True)
        shutil.copyfile(os.path.abspath(__file__), os.path.join(out, "tools", "redact.py"))
        print(f"private commit {commit}; {len(att)} attacker entries; {R.n_exact} entry occurrences and "
              f"{R.n_quote} quotes redacted; {sum(e['status'] == 'redacted' for e in manifest['files'])} files "
              f"redacted, {len(EXCLUDE & set(files))} withheld -> {out}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def check(args):
    pub = args.check
    man = json.load(open(os.path.join(pub, "provenance", "manifest.json"), encoding="utf-8"))
    tmp = tempfile.mkdtemp(prefix="redact_check_")
    try:
        args.out, args.force, args.readme, args.rev = os.path.join(tmp, "o"), False, None, man["private_commit"]
        build(args)
        ok = True
        for e in man["files"]:
            raw = open(os.path.join(tmp, "o", e["path"]), "rb").read() if e["status"] != "withheld" else None
            orig = subprocess.run(["git", "-C", args.src, "show", f"{args.rev}:{e['path']}"], check=True,
                                  capture_output=True).stdout
            if sha(orig) != e["sha256_original"]:
                ok = False; print("ORIGINAL MISMATCH", e["path"])
            if e["status"] in ("copied", "redacted"):
                cur = open(os.path.join(pub, e["path"]), "rb").read()
                if not (sha(raw) == sha(cur) == e["sha256_public"]):
                    ok = False; print("PUBLIC MISMATCH", e["path"])
        print("OK: the public files are the redaction of the private commit" if ok else "FAILED")
        sys.exit(0 if ok else 1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="checkout of the private repository")
    ap.add_argument("--rev", default="HEAD")
    ap.add_argument("--out")
    ap.add_argument("--readme", help="README of the public release (replaces README.md)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check", metavar="PUBLIC_DIR", help="rebuild from --src and compare with PUBLIC_DIR")
    a = ap.parse_args()
    check(a) if a.check else build(a)
