"""Offline count-language-model demonstration. Uses separately built projects."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


APPS = {
    "SyntheticRecords": ("synthetic", "synthetic_cli.py"),
    "RecordStream": ("recordstream", "recordstream_cli.py"),
    "TextPrep": ("textprep", "textprep_cli.py"),
    "ExactDedup": ("dedup", "filter_cli.py"),
    "DatasetRoute": ("route", "route_cli.py"),
    "Tokenizer": ("bpe", "bpe_cli.py"),
    "BigramLM": ("lm", "lm_cli.py"),
}
BACKENDS = ("c", "cpp", "python")


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(data):
    return sha256(data).hexdigest()


def demo(root, backend, work):
    """Fit a small categorical transition model on the training partition only."""
    if backend not in BACKENDS:
        raise ValueError("unknown backend")
    work.mkdir(parents=True, exist_ok=False)

    def run(project, args, data=b""):
        native, script = APPS[project]
        rev = "0.3.0" if project == "Tokenizer" else "0.1.0"
        folder = root / (project + "-v" + rev)
        command = ([sys.executable, "-B", folder / "python" / script] if backend == "python"
                   else [folder / "build" / (native + "-" + backend)])
        result = subprocess.run(command + list(map(str, args)), input=data,
                                timeout=120, capture_output=True)
        if result.returncode or result.stderr:
            raise RuntimeError((project, result.returncode, result.stderr[:300]))
        return result.stdout

    data = run("SyntheticRecords", [24000, 42])
    lines = run("RecordStream", ["--emit"], data)
    clean = run("TextPrep", ["--lower"], lines)
    unique = run("ExactDedup", [], clean)
    split = run("DatasetRoute", [42, 2000, 4], unique)
    partitions = {b"train": [], b"validation": []}
    for row in split.splitlines():
        group, _, record = row.split(b"\t", 2)
        partitions[group].append(record)
    train, held = partitions[b"train"], partitions[b"validation"]
    check((len(train), len(held)) == (3282, 814), "unexpected dataset")
    check(set(train).isdisjoint(held), "data leakage")
    corpus = b"\n".join(train) + b"\n"
    vocab_path = work / "tokenizer.bpe"
    vocab_bytes = run("Tokenizer", ["train-stream", 440, 2], corpus)
    vocab_path.write_bytes(vocab_bytes)
    table = {}
    for line in run("Tokenizer", ["vocab", vocab_path]).splitlines():
        key, value = line.split(b"\t")
        table[int(key)] = bytes.fromhex(value.decode("ascii"))

    def tokenize(records):
        text = b"\n".join(records) + b"\n"
        tokens = run("Tokenizer", ["encode", vocab_path], text)
        check(run("Tokenizer", ["decode", vocab_path], tokens) == text, "BPE round trip")
        rows, current = [], []
        for token in map(int, tokens.split()):
            if token == 10:
                rows.append(current)
                current = []
            elif token != 32:
                current.append(token)
        # The generated four-word grammar has one learned piece per word.
        check(len(rows) == len(records) and not current, "document boundaries")
        for doc, record in zip(rows, records):
            check(len(doc) == 4 and b" ".join(table[t] for t in doc) == record,
                  "expected one piece per synthetic word")
        return rows

    train_tokens = tokenize(train)
    # Compact only observed training pieces. ID 0 starts a row, ID 1 ends it.
    active = sorted({x for doc in train_tokens for x in doc})
    mapping = {token: i + 2 for i, token in enumerate(active)}
    classes = len(active) + 2
    words = ["<start>", "<end>"] + [table[t].decode("ascii") for t in active]
    mapping_bytes = (json.dumps(dict(pieces=active, words=words), indent=2) + "\n").encode()
    (work / "mapping.json").write_bytes(mapping_bytes)

    def prepare(rows):
        if any(t not in mapping for doc in rows for t in doc):
            raise ValueError("fixture outside the frozen training vocabulary")
        return b"".join(("0 " + " ".join(str(mapping[t]) for t in doc) + " 1\n")
                        .encode("ascii") for doc in rows)

    encoded = prepare(train_tokens)
    eval_ids = prepare(tokenize(held))
    rows = encoded.splitlines(keepends=True)
    cut = len(rows) // 2
    initial = work / "initial.bgm"
    initial.write_bytes(run("BigramLM", ["train", classes]))
    checkpoint = work / "half.bgm"
    checkpoint.write_bytes(run("BigramLM", ["train", classes], b"".join(rows[:cut])))
    manifest = dict(format="DEMO1", tokenizer=digest(vocab_bytes), mapping=digest(mapping_bytes),
                    training_ids=digest(encoded), completed_rows=cut, model=digest(checkpoint.read_bytes()))
    meta = work / "checkpoint.json"
    meta.write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii")
    restored = json.loads(meta.read_text(encoding="ascii"))
    check(restored == manifest and digest(checkpoint.read_bytes()) == restored["model"]
          and digest(vocab_path.read_bytes()) == restored["tokenizer"]
          and digest((work / "mapping.json").read_bytes()) == restored["mapping"],
          "checkpoint identity mismatch")
    # Each command runs in a fresh process and must load its own state.
    resumed = run("BigramLM", ["resume", checkpoint],
                  b"".join(rows[restored["completed_rows"]:]))
    full = run("BigramLM", ["train", classes], encoded)
    check(full == resumed, "restored weights differ")
    model = work / "trained.bgm"
    model.write_bytes(resumed)

    def loss(path):
        value = float(run("BigramLM", ["evaluate", path], eval_ids))
        check(math.isfinite(value) and value >= 0, "nonfinite or negative NLL")
        return value

    before, after = loss(initial), loss(model)
    check(abs(before - math.log(classes)) < 1e-9, "uniform baseline")
    check(after < before, "held-out loss did not improve")
    greedy = int(run("BigramLM", ["greedy", model, 0]))
    samples = []
    for seed in (42, 43, 44):
        raw = run("BigramLM", ["generate", model, 0, 12, seed])
        ids = list(map(int, raw.split()))
        check(len(ids) == 12 and all(0 <= t < classes for t in ids), "generation")
        shown = ids[:ids.index(1)] if 1 in ids else ids
        samples.append({"seed": seed, "text": " ".join(words[t] for t in shown)})
    output = dict(backend=backend, architecture="add-one bigram", train_documents=len(train),
                  validation_documents=len(held), vocabulary_size=len(table), classes=classes,
                  overlap=0, validation_targets=5 * len(held), validation_nll_before=before,
                  validation_nll_after=after, perplexity_before=math.exp(before),
                  perplexity_after=math.exp(after), model_sha256=digest(full),
                  checkpoint_equals_uninterrupted=True, checkpoint=manifest,
                  greedy_first=words[greedy], samples=samples)
    (work / "results.json").write_text(json.dumps(output, indent=2)+"\n", encoding="ascii")
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--backend", choices=(*BACKENDS, "all"), default="all")
    ap.add_argument("--output", type=Path, help="new directory, omit to use temporary files")
    args = ap.parse_args()
    with TemporaryDirectory() as temp:
        work = args.output if args.output else Path(temp)
        if args.output:
            work.mkdir(parents=True, exist_ok=False)
        names = BACKENDS if args.backend == "all" else [args.backend]
        results = [demo(args.root.resolve(), b, work / b) for b in names]
        for row in results[1:]:
            for key in ("checkpoint", "model_sha256", "greedy_first", "samples"):
                check(row[key] == results[0][key], key + " differs")
            check(abs(row["validation_nll_after"] - results[0]["validation_nll_after"]) < 1e-9,
                  "loss differs")
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
