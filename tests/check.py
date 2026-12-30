"""Exercise all three backends and independently inspect one checkpoint."""
from pathlib import Path
import hashlib
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
import zlib

script = Path(__file__).resolve().parents[1] / "demo.py"
if not __debug__:
    sys.exit("run without -O")
with tempfile.TemporaryDirectory() as tmp:
    target = Path(tmp) / "trial"
    command = [sys.executable, "-B", script, "--output", target]
    t0 = time.perf_counter()
    rows = json.loads(subprocess.check_output(command, timeout=180))
    print("Three CPU backends, total seconds", round(time.perf_counter() - t0, 4))
    assert len(rows) == 3
    for row in rows:
        assert row["checkpoint_equals_uninterrupted"] and row["classes"] == 34
        assert 0 < row["validation_nll_after"] < math.log(34)
        assert row["validation_documents"] == 814
        wire = (target / row["backend"] / "trained.bgm").read_bytes()
        assert hashlib.sha256(wire).hexdigest() == row["model_sha256"]
        assert struct.unpack_from("<4sI", wire) == (b"BGM1", 34)
        assert zlib.crc32(wire[:-4]) == struct.unpack_from("<I", wire, len(wire)-4)[0]
        assert sum(struct.unpack("<1156I", wire[8:-4])) == 3282 * 5
    assert subprocess.run(command, capture_output=True, timeout=10).returncode != 0
    print(json.dumps(rows[0], indent=2))
    for filename in ("trained.bgm", "half.bgm", "initial.bgm", "mapping.json",
                     "checkpoint.json", "tokenizer.bpe"):
        reference = (script.parent / "reference" / filename).read_bytes()
        for backend in ("c", "cpp", "python"):
            if (target / backend / filename).read_bytes() != reference:
                raise AssertionError((backend, filename))
