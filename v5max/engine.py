"""FP8-only, single-GPU expert staging. One instance per local benchmark or batch.
The installed ComfyUI and Drama 3 remain unchanged. No tensors are shared with other executions.
"""

import ctypes
import os
import time
import contextlib
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate
import torch
import comfy.ops
from drama3 import offload as off
from drama3 import kernels


def copy_one(src, dst, expert, position):
    for (addr, size), target in zip(src, dst):
        ctypes.memmove(target + position * size, addr + expert * size, size)


class Staged(off.ExpertStore):
    """A small host staging area, used only while the enclosing generation holds a VRAM cache."""

    def __init__(self, original, mode, path):
        super().__init__(original.cache_bytes, False)
        self.banks = original.banks
        self.exact = mode in ("exact", "exactbatch")
        self.size = 8
        self.copies = ThreadPoolExecutor(6, thread_name_prefix="fp8-stage")
        self.source = []
        for pair in self.banks:
            assert all(isinstance(b, off.FP8HostBank) for b in pair)
            assert all(v.is_contiguous() and v.device.type == "cpu" for b in pair for v in b.fields.values())
            self.source.append(
                [(v.data_ptr(), v.nbytes // b.num_experts) for b in pair for v in b.fields.values()]
            )
        self.worker_stats = []
        self.routes = bytearray()
        self.disk = None
        if os.environ.get("D3_IO", "nvme") == "nvme":
            from .tier import Tier

            self.disk = Tier(path, self.banks)
            self.disk.check(self.banks)

    def stop(self):
        self.copies.shutdown()
        if self.disk:
            self.disk.stop()

    @contextlib.contextmanager
    def session(self, device, patchers, cpu_decode, rows, cpu_experts=True):
        if self.cache is not None:
            yield
            return
        with super().session(device, patchers, cpu_decode, rows, cpu_experts):
            cache = self.cache
            self.total = cache.count
            if self.total < len(self.banks) * 8:
                raise RuntimeError("Not enough VRAM for eight expert slots per layer")
            self.scratch = [
                {
                    k: torch.empty((self.size * b.rows(k), *v.shape[1:]), dtype=v.dtype, pin_memory=True)
                    for k, v in b.fields.items()
                }
                for b in self.banks[0]
            ]
            self.target = [v.data_ptr() for bank in self.scratch for v in bank.values()]
            self.gpu_stage = (
                [{k: torch.empty_like(v, device=device) for k, v in bank.items()} for bank in self.scratch]
                if self.exact
                else None
            )
            self.slots = [{} for _ in self.banks]
            self.score = [[0.0] * 256 for _ in self.banks]
            self.ranges = [
                (i * self.total // len(self.banks), (i + 1) * self.total // len(self.banks))
                for i in range(len(self.banks))
            ]
            self.pending = False
            self.gain = 1.0
            self.ready = torch.cuda.Event()
            self.start_stats()
            try:
                yield
            finally:
                if self.pending:
                    self.ready.synchronize()
                self.scratch = self.gpu_stage = self.ready = self.target = None
                self.slots = None

    def start_stats(self):
        self.stats = dict(
            prefill_experts=0,
            prefill_loaded=0,
            decode_load_wait=0.0,
            prefill_load_wait=0.0,
            decode_misses=0,
            decode_hits=0,
        )
        self.worker_stats.append(self.stats)

    def stage(self, layer, miss, phase):
        if not miss:
            return
        if self.pending:
            self.ready.synchronize()
            self.pending = False
        t = time.perf_counter()
        if len(miss) > self.size or min(miss) < 0 or max(miss) >= 256:
            raise ValueError("Invalid FP8 routing")
        if self.disk:
            jobs = self.disk.reserve(layer, miss, phase)
            futures = [self.copies.submit(self.disk.fetch, job, self.target) for job in jobs]
        else:
            futures = [
                self.copies.submit(copy_one, self.source[layer], self.target, e, i)
                for i, e in enumerate(miss)
            ]
        try:
            for f in futures:
                f.result()
        except BaseException:
            self.copies.shutdown(wait=True, cancel_futures=True)
            raise
        self.stats[phase + "_load_wait"] += time.perf_counter() - t
        if self.exact:
            for b, tmp, gpu in zip(self.banks[layer], self.scratch, self.gpu_stage):
                for name, tensor in tmp.items():
                    n = b.rows(name) * len(miss)
                    gpu[name][:n].copy_(tensor[:n], non_blocking=True)
            self.mark()

    def mark(self):
        self.ready.record()
        self.pending = True

    def prefill_host(self, layer, banks, sorted_x, counts):
        cache = self.cache
        offsets = list(accumulate([0] + counts))
        live = self.slots[layer]
        lo, hi = self.ranges[layer]
        used = [e for e, n in enumerate(counts) if n]
        keep = set(
            sorted((e for e in used if e not in live), key=counts.__getitem__, reverse=True)[
                : hi - lo - len(live)
            ]
        )
        self.stats["prefill_experts"] += len(used)
        self.stats["prefill_loaded"] += sum(e not in live for e in used)
        out = torch.empty_like(sorted_x)
        sizes = [b.rows("weight") for b in banks]
        for i in range(0, len(used), self.size):
            experts = used[i : i + self.size]
            start, end = offsets[experts[0]], offsets[experts[-1] + 1]
            miss = [e for e in experts if e not in live]
            self.stage(layer, miss, "prefill")
            groups = []
            for e in experts:
                idx = miss.index(e) if e in miss else 0
                if e in keep:
                    live[e] = lo + len(live)
                slot = live.get(e, -1)
                groups.append((idx, slot, int(e in keep), offsets[e] - start, counts[e]))
                if self.exact:
                    if e in miss:
                        fields = [b.take(src, idx, idx + 1) for b, src in zip(banks, self.gpu_stage)]
                        if slot >= 0:
                            cache._fill(slot, fields)
                    else:
                        fields = [cache.slot_fields(j, slot) for j in range(2)]
                    weight = banks[0].weight(fields[0], sorted_x.device)
                    window = slice(offsets[e], offsets[e + 1])
                    hidden = comfy.ops._swiglu_eager(torch.nn.functional.linear(sorted_x[window], weight))
                    out[window] = torch.nn.functional.linear(
                        hidden, banks[1].weight(fields[1], sorted_x.device)
                    )
            if not self.exact:
                table = torch.tensor(groups, dtype=torch.int32, device=sorted_x.device)
                part = off.grouped_experts(
                    sorted_x[start:end],
                    table,
                    cache.fields,
                    self.scratch,
                    sizes,
                    "fp8",
                    (None, None),
                    cache.always,
                )
                out[start:end] = part
                self.mark()
        return out

    def forward(self, layer, x, topk_idx, topk_weight):
        if x.shape[0] != 1:
            return self.prefill(layer, self.banks[layer], x, topk_idx, topk_weight)
        route = topk_idx[0].tolist()
        self.routes.extend(route)
        banks = self.banks[layer]
        cache = self.cache
        live = self.slots[layer]
        scores = self.score[layer]
        lo, hi = self.ranges[layer]
        miss = [e for e in route if e not in live]
        available = hi - lo - len(live)
        evict = iter(sorted((e for e in live if e not in route), key=scores.__getitem__))
        for e in miss:
            if available:
                slot = lo + len(live)
                available -= 1
            else:
                slot = live.pop(next(evict))
            live[e] = slot
        # Only relative frequency matters. Rescale all 256 scores occasionally.
        if layer == 0:
            self.gain *= 1.0054299011
            if self.gain > 10000:
                for values in self.score:
                    for i in range(len(values)):
                        values[i] /= self.gain
                self.gain = 1.0
        for e in route:
            scores[e] += self.gain
        n = len(miss)
        self.stats["decode_misses"] += n
        self.stats["decode_hits"] += len(route) - n
        cache.reads[0] += len(route) - n
        cache.reads[1] += n
        self.stage(layer, miss, "decode")
        if self.exact:
            for i, e in enumerate(miss):
                cache._fill(live[e], [b.take(src, i, i + 1) for b, src in zip(banks, self.gpu_stage)])
            slots = torch.tensor([live[e] for e in route], device=x.device)
            gu, down = (b.weight(cache.gather(j, slots), x.device) for j, b in enumerate(banks))
            return off.experts_decode(x, gu, down, topk_weight[0])
        ids = torch.tensor(
            [miss.index(e) if e in miss else 0 for e in route], device=x.device, dtype=torch.long
        )
        plan = torch.tensor([(live[e], int(e in miss)) for e in route], device=x.device, dtype=torch.int32)
        gu = kernels.gemv_fp8(x.float(), ids, plan, cache.fields[0], self.scratch[0], banks[0].rows("weight"))
        gate, up = gu.chunk(2, dim=-1)
        result = kernels.gemv_fp8(
            torch.nn.functional.silu(gate) * up,
            ids,
            plan,
            cache.fields[1],
            self.scratch[1],
            banks[1].rows("weight"),
        )
        self.mark()
        return kernels.weighted_sum(result, topk_weight[0].float())


def configure(model, mode, path):
    if mode != "exactbatch":
        raise ValueError(mode)
    if not model.config.fp8_experts or model.second is not None:
        raise ValueError("Single GPU FP8 only")
    if not kernels.available(model.patcher.load_device):
        raise RuntimeError("CUDA kernel compilation failed")
    from .pipeline import Pipeline

    optimized = Pipeline(model, mode, path)
    limit = int(os.getenv("V3_GPU_MIB", "0"))
    if limit:
        optimized.cache_bytes = limit * 1024**2
    for block in model.model.model.layers:
        block.mlp.experts.store = optimized
    model.experts = optimized
