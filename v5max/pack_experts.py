"""Reorder local FP8 experts into contiguous 3 MiB reads. Never touch the source file."""

from pathlib import Path
import os, json, hashlib, sys, shutil, time

from .layout import CACHE as BASE, MODEL as SOURCE
PACK = BASE / "experts.fp8pack"
REPORT = BASE / "packing.json"
STRIDE = 3 * 1024**2
WEIGHTS = 40 * 256 * STRIDE
SCALE_TOTAL = 40 * 256 * 768
SHA = "444b5ebd16b797bc3170e29bf5d9f46060cbc704f9f620da7ee479c83390359c"


def header(fp):
    size=int.from_bytes(fp.read(8),"little")
    if not 2<=size<=64*1024**2:
        raise ValueError("Invalid model header length")
    idx=json.loads(fp.read(size))
    pos = fp.tell()

    def span(layer, proj, kind):
        item = idx[f"model.layers.{layer}.mlp.experts.{proj}_{kind}"]
        start, end = item["data_offsets"]
        if item["dtype"] != ("F8_E4M3" if kind == "weight" else "F32") or item["shape"][0] != 256:
            raise ValueError("Unexpected source layout")
        size = (
            (2097152 if proj == "gate_up" else 1048576)
            if kind == "weight"
            else (512 if proj == "gate_up" else 256)
        )
        if end - start != size * 256:
            raise ValueError("Unexpected expert shape")
        return pos + start, size

    return [[span(l, p, k) for k in ("weight", "scale") for p in ("gate_up", "down")] for l in range(40)]


def block(fp, offset, length):
    fp.seek(offset)
    b = fp.read(length)
    if len(b) != length:
        raise EOFError
    return b


def compute_hash(f):
    with f.open("rb") as p:
        return hashlib.file_digest(p, "sha256").hexdigest()


def build():
    tmp = PACK.with_suffix(".building")
    if tmp.exists() or PACK.exists():
        raise FileExistsError("Do not overwrite an existing pack")
    if shutil.disk_usage(BASE).free < WEIGHTS + SCALE_TOTAL + 2**30:
        raise OSError("Insufficient space")
    with SOURCE.open("rb") as a, tmp.open("xb") as b:
        idx = header(a)
        chunk = 16
        for l, spans in enumerate(idx):
            for e in range(0, 256, chunk):
                data = [block(a, o + e * n, chunk * n) for o, n in spans[:2]]
                for i in range(chunk):
                    for v, (_, n) in zip(data, spans[:2]):
                        b.write(memoryview(v)[i * n : (i + 1) * n])
            if l % 5 == 4:
                print("Packed", l + 1, "layers", flush=True)
        if b.tell() != WEIGHTS:
            raise ValueError("Incorrect payload size")
        for spans in idx:
            for o, n in spans[2:]:
                b.write(block(a, o, n * 256))
        b.flush()
        os.fsync(b.fileno())
    return tmp


def verify(target):
    if target.stat().st_size != WEIGHTS + SCALE_TOTAL:
        raise ValueError("Length mismatch")
    digest = hashlib.sha256()
    with SOURCE.open("rb") as a, target.open("rb") as b:
        idx = header(a)
        # Read the packed file back independently. Byte comparison includes every expert and block scale.
        nchecked = 0
        for l, spans in enumerate(idx):
            for first in range(0, 256, 16):
                records = block(b, (l * 256 + first) * STRIDE, 16 * STRIDE)
                digest.update(records)
                for part, (off, n) in enumerate(spans[:2]):
                    original = block(a, off + first * n, 16 * n)
                    for j in range(16):
                        start = j * STRIDE + part * 2097152
                        if records[start : start + n] != original[j * n : (j + 1) * n]:
                            raise ValueError(f"Different FP8 data at layer {l}, expert {first+j}")
                        nchecked += 1
            if l % 5 == 4:
                print("Verified", l + 1, "layers", flush=True)
        for l, spans in enumerate(idx):
            for off, n in spans[2:]:
                scales = b.read(256 * n)
                digest.update(scales)
                if scales != block(a, off, 256 * n):
                    raise ValueError("Differing FP32 scales")
                nchecked += 256
    print("Checking full source SHA-256", flush=True)
    actual = compute_hash(SOURCE)
    if actual != SHA:
        raise ValueError("Source fingerprint differs from the installed manifest")
    return dict(
        pack_version=1,
        source=SOURCE.name,
        file=PACK.name,
        sha256=digest.hexdigest(),
        source_sha256=actual,
        source_bytes=SOURCE.stat().st_size,
        source_stamp=SOURCE.stat().st_mtime_ns,
        pack_stamp=target.stat().st_mtime_ns,
        expert_count=10240,
        weight_bytes=WEIGHTS,
        scale_bytes=SCALE_TOTAL,
        bytes=target.stat().st_size,
        record_bytes=STRIDE,
        exact_sections=nchecked,
        all_bytes_identical=True,
    )


if __name__ == "__main__":
    BASE.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    stamp = SOURCE.stat().st_mtime_ns
    target = PACK if "--verify" in sys.argv else build()
    written = time.perf_counter()
    report = verify(target)
    if stamp != SOURCE.stat().st_mtime_ns:
        raise RuntimeError("Weights changed during verification")
    if target != PACK:
        target.rename(PACK)
    report["pack_stamp"] = PACK.stat().st_mtime_ns
    report["build_s"] = written - t
    report["verify_s"] = time.perf_counter() - written
    tmp = REPORT.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf8")
    tmp.replace(REPORT)
    print(json.dumps(report), flush=True)
