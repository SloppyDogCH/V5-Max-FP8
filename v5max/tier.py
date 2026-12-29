"""Read the original safetensors weights by byte offset using bounded, aligned Windows reads.
No staging files. Raw bytes and FP32 scale metadata are never converted on disk.
"""

from pathlib import Path
from ctypes import (
    string_at,
    WinDLL,
    c_void_p,
    c_uint32,
    c_int64,
    c_wchar_p,
    byref,
    get_last_error,
    WinError,
    memmove,
    addressof,
    create_string_buffer,
)
from threading import local
from collections import OrderedDict
import json
import torch
import psutil
from .pack_experts import PACK, REPORT, STRIDE, SOURCE, SHA, WEIGHTS, SCALE_TOTAL
import os

api = WinDLL("kernel32", use_last_error=True)
create = api.CreateFileW
create.argtypes = [c_wchar_p, c_uint32, c_uint32, c_void_p, c_uint32, c_uint32, c_void_p]
create.restype = c_void_p
seek = api.SetFilePointerEx
seek.argtypes = [c_void_p, c_int64, c_void_p, c_uint32]
read = api.ReadFile
read.argtypes = [c_void_p, c_void_p, c_uint32, c_void_p, c_void_p]
close = api.CloseHandle
close.argtypes = [c_void_p]
MiB = 1024**2


class Reader:
    def __init__(self, path):
        # GENERIC_READ, shared read/write/delete, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING
        self.handle = create(str(path), 0x80000000, 7, None, 3, 0x20000000, None)
        if self.handle == c_void_p(-1).value:
            raise WinError(get_last_error())

    def fetch(self, offset, dst, n):
        if n % 4096 or dst % 4096 or offset % 4096:
            raise ValueError("unaligned read")
        if not seek(self.handle, offset, None, 0):
            raise WinError(get_last_error())
        got = c_uint32()
        if not read(self.handle, dst, n, byref(got), None):
            raise WinError(get_last_error())
        if got.value != n:
            raise IOError(f"Short read: {got.value} of {n}")

    def release(self):
        if self.handle is not None:
            close(self.handle)
            self.handle = None


class Tier:
    def __init__(self, path, banks):
        self.path = path
        self.workers = local()
        self.opened = []
        self.scales = []
        self.file_offsets = []
        self.sizes = (2 * MiB, MiB)
        self.stride = STRIDE
        if Path(path).resolve() != SOURCE.resolve():
            raise ValueError("The FP8 pack is bound to the verified Alpha checkpoint")
        meta = json.loads(REPORT.read_text(encoding="utf8"))
        if not (
            meta["all_bytes_identical"]
            and meta["source_sha256"] == SHA
            and meta["pack_version"] == 1
            and meta["pack_stamp"] == PACK.stat().st_mtime_ns
            and PACK.stat().st_size == WEIGHTS + SCALE_TOTAL
            and meta["source_stamp"] == SOURCE.stat().st_mtime_ns
            and meta["source_bytes"] == SOURCE.stat().st_size
        ):
            raise ValueError("Revalidate the source and aligned cache with Run.cmd verify")
        self.path = str(PACK)
        with PACK.open("rb") as fp:
            fp.seek(WEIGHTS)
            for l, pair in enumerate(banks):
                fields = []
                for j, bank in enumerate(pair):
                    if bank.fields["weight"].nbytes != 256 * self.sizes[j] or bank.fields[
                        "scale"
                    ].nbytes != 256 * (512 >> j):
                        raise ValueError("Unexpected projection geometry")
                    buf = bytearray(256 * (512 >> j))
                    if fp.readinto(buf) != len(buf):
                        raise EOFError
                    fields.append(buf)
                self.scales.append(fields)
                self.file_offsets.append((l * 256 * STRIDE, l * 256 * STRIDE + 2 * MiB))
        # Leave memory for the dense layers, codec and unrelated Windows applications.
        avail = psutil.virtual_memory().available // MiB
        # Bound the page-locked expert pool separately from the mapped dense weights,
        # including the remaining commit limit, so busy machines can use fewer slots.
        from ctypes import c_uint64, Structure, sizeof

        class MemoryStatus(Structure):
            _fields_ = [("length", c_uint32), ("load", c_uint32)] + [
                (k, c_uint64) for k in ("ram", "available", "limit", "headroom", "va", "freeva", "extended")
            ]

        status = MemoryStatus()
        status.length = sizeof(status)
        if not api.GlobalMemoryStatusEx(byref(status)):
            raise WinError(get_last_error())
        room = max(
            0,
            min(int(os.environ.get("D3_MIB", "9984")), avail - 10000, status.headroom // MiB - 14900, 11760),
        )
        if room < 960:
            raise MemoryError("Not enough memory available to run V5 Max now")
        print("RAM budget", avail, "MiB available,", status.headroom // MiB, "MiB commit left", flush=True)
        self.per_layer = int(room * MiB // self.stride // len(banks))
        self.live = [OrderedDict() for _ in banks]
        self.depth = max(1, min(4, int(os.getenv("V5_DEPTH", "1"))))
        count = self.per_layer * len(banks) + 8 * self.depth
        self.pool = torch.empty(count * self.stride + 4096, dtype=torch.uint8)
        self.base = (self.pool.data_ptr() + 4095) & ~4095
        self.scale_ptrs = [
            [
                (s.data_ptr(), s.nbytes // 256)
                for s in map(lambda buf: torch.frombuffer(buf, dtype=torch.uint8), pair)
            ]
            for pair in self.scales
        ]
        self.access = 0
        self.hits = 0
        self.seed = set()
        self.loaded = 0
        print("tier", self.per_layer, "slots/layer, RAM limit MiB", self.pool.nbytes // MiB, flush=True)

    def check(self, banks):
        # Compare aligned reads against the native safetensors mappings at all 40 layers.
        probe = [create_string_buffer(v.nbytes // 256) for b in banks[0] for v in b.fields.values()]
        dst = [addressof(b) for b in probe]
        for layer, pair in enumerate(banks):
            e = (layer * 79) % 256 if layer != 39 else 255
            self.fetch((layer, e, 0, self.base, False), dst)
            for i, v in enumerate(v for b in pair for v in b.fields.values()):
                n = v.nbytes // 256
                if string_at(v.data_ptr() + e * n, n) != probe[i].raw:
                    raise ValueError(f"FP8 block mismatch in layer {layer} field {i}")
        print("FP8 source check passed on 40 layers (weight and scale pairs)", flush=True)

    def reserve(self, layer, miss, phase):
        live = self.live[layer]
        tasks = []
        # Claim all current hits before evicting slots. Each scheduled read has its own target.
        for e in miss:
            if e in live:
                live.move_to_end(e)
        for i, e in enumerate(miss):
            hit = e in live
            if phase == "decode":
                self.access += 1
                self.hits += int(hit)
            if hit:
                slot = live[e]
            elif phase == "prefill" and e in self.seed and len(live) < self.per_layer:
                slot = next(a for a in range(self.per_layer) if a not in live.values())
                live[e] = slot
            elif phase == "prefill" or self.per_layer < 8:
                slot = self.per_layer + i
            else:
                if len(live) < self.per_layer:
                    slot = next(a for a in range(self.per_layer) if a not in live.values())
                else:
                    slot = live.popitem(last=False)[1]
                live[e] = slot
            idx = (
                layer * self.per_layer + slot
                if slot < self.per_layer
                else len(self.live) * self.per_layer + i
            )
            addr = self.base + idx * self.stride
            tasks.append((layer, e, i, addr, hit))
            self.loaded += int(not hit)
        return tasks

    def fetch(self, task, target):
        layer, e, i, addr, hit = task
        if not hasattr(self.workers, "reader"):
            rd = Reader(self.path)
            self.workers.reader = rd
            self.opened.append(rd)
        rd = self.workers.reader
        if not hit:
            rd.fetch(self.file_offsets[layer][0] + self.stride * e, addr, self.stride)
        for j, size in enumerate(self.sizes):
            memmove(target[j * 2] + i * size, addr + j * (2 * MiB), size)
            scale, s = self.scale_ptrs[layer][j]
            memmove(target[j * 2 + 1] + i * s, scale + e * s, s)

    def stop(self):
        for r in self.opened:
            r.release()
        self.opened = []

    def pointers(self, layer, expert, slot):
        addr = self.base + (layer * self.per_layer + slot) * self.stride
        args = []
        for j, size in enumerate(self.sizes):
            scale, s = self.scale_ptrs[layer][j]
            args.extend((addr + self.file_offsets[layer][j] % 4096, scale + expert * s))
            addr += size
        return args

    def warm(self, task):
        layer, e, i, addr, hit = task
        if hit:
            return
        if not hasattr(self.workers, "reader"):
            rd = Reader(self.path)
            self.workers.reader = rd
            self.opened.append(rd)
        rd = self.workers.reader
        rd.fetch(self.file_offsets[layer][0] + self.stride * e, addr, self.stride)
