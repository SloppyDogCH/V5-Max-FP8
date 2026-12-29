"""Data movement and expert execution for a single, local FP8 batch."""

import contextlib
import ctypes
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter as now

import torch
from drama3 import kernels, offload as off
from .engine import Staged

HERE = Path(__file__).resolve().parent


class Pipeline(Staged):
    def __init__(self, model, mode, path):
        super().__init__(model.experts, mode, path)
        assert self.disk and len(self.banks) == 40 and self.size == 8
        self.look = int(os.getenv("D3_LOOK", "0"))
        self.cutoff = max(1, min(16, int(os.getenv("D3_CUTOFF", "16"))))
        self.host = int(os.getenv("D3_CPU", "0"))
        self.prefill_ahead = int(os.getenv("D3_PF", "1"))
        if self.host or not self.exact or not 0 <= self.look <= 3:
            raise ValueError("This build requires the exactbatch GPU profile")
        if self.exact:
            self.fused = torch.cuda._compile_kernel((HERE / "stage.cu").read_text(), "stage_bf")
        self.hints = []
        if self.look:
            blocks = model.model.model.layers
            steps = 2 if int(os.getenv("V4_FAR", "0")) else 1
            for i, a in enumerate(blocks[:-1]):
                matrices = []
                for b in blocks[i + 1 : i + 1 + steps]:
                    r = (1 + b.post_attention_layernorm.weight.float()) / (
                        1 + a.post_attention_layernorm.weight.float()
                    ).clamp(min=0.001)
                    matrices.append((b.mlp.gate.weight.float() * r).bfloat16())
                self.hints.append(torch.cat(matrices, 0).cuda().contiguous())
        self.router = None
        self.backbone = model.model.model
        self.future = []
        self.forecast = None
        self.queued = None
        self.pf_work = None
        self.io = None
        self.pipes = []
        if os.getenv("D3_NATIVE", "0") == "1":
            from .streams import Streams

            self.io = Streams(self.disk)
            self.hard_check()
            if self.disk.depth > 1:
                self.pipes = [self.io] + [Streams(self.disk) for _ in range(self.disk.depth - 1)]

    def hard_check(self):
        import ctypes

        # Verify a complete 8-entry group, not just the first block of each bank.
        probe = [
            ctypes.create_string_buffer(v.nbytes // 32) for b in self.banks[0] for v in b.fields.values()
        ]
        dst = [ctypes.addressof(buf) for buf in probe]
        for l in [0, 39]:
            group = [0, 5, 67, 77, 127, 150, 245, 255]
            jobs = self.disk.reserve(l, group, "prefill")
            self.io.launch(jobs, dst)[0].result()
            for i, t in enumerate(v for b in self.banks[l] for v in b.fields.values()):
                n = t.nbytes // 256
                for offset, expert in enumerate(group):
                    if ctypes.string_at(t.data_ptr() + expert * n, n) != ctypes.string_at(
                        dst[i] + offset * n, n
                    ):
                        raise ValueError("Native read test failed")
        self.disk.loaded -= 16
        print("Native overlapped FP8 read check passed", flush=True)

    def stop(self):
        for pipe in self.pipes[1:]:
            pipe.close()
        if self.io:
            self.io.close()
        if self.host:
            self.avx.shutdown()
        super().stop()

    def start_stats(self):
        super().start_stats()
        self.stats.update(
            graph_steps=0,
            cpu_experts=0,
            lookups_sent=0,
            useful_lookahead=0,
            prefetched_blocks=0,
            route_wait_s=0.0,
            cpu_tail_s=0.0,
            prediction_wait_s=0.0,
            sync_points=0,
        )

    @contextlib.contextmanager
    def session(self, device, patchers, cpu_decode, rows, cpu_experts=True):
        if self.cache is not None:
            yield
            return
        with super().session(device, patchers, cpu_decode, rows, cpu_experts):
            self.aux = [
                {k: torch.empty_like(t, pin_memory=True) for k, t in bank.items()} for bank in self.scratch
            ]
            self.aux_ptrs = [t.data_ptr() for b in self.aux for t in b.values()]
            self.buffers = [self.scratch, self.aux]
            for _ in range(len(self.pipes) - 2):
                self.buffers.append(
                    [
                        {k: torch.empty_like(t, pin_memory=True) for k, t in bank.items()}
                        for bank in self.scratch
                    ]
                )
            self.addresses = [[v.data_ptr() for b in buf for v in b.values()] for buf in self.buffers]
            self.used_events = [torch.cuda.Event() for _ in self.buffers]
            self.stats["prefill_depth"] = self.disk.depth
            self.plan = torch.empty((8, 2), dtype=torch.int32, pin_memory=True)
            self.ids = torch.empty(8, dtype=torch.long, pin_memory=True)
            self.gplan = self.plan.numpy()
            self.gids = self.ids.numpy()
            self.routes_cpu = torch.empty(40, dtype=torch.long, pin_memory=True)
            self.route_event = torch.cuda.Event()
            self.route_view = self.routes_cpu.numpy()
            if self.host:
                self.host_x = torch.empty(2048, pin_memory=True, dtype=torch.float32)
                self.host_y = torch.empty((8, 2048), pin_memory=True, dtype=torch.float32)
            graph = None
            if os.getenv("D3_GRAPH", "0") == "1":
                from .dense import DenseGraph

                graph = DenseGraph(self.backbone, self, device)
            try:
                if os.getenv("V3_NATIVE", "1") == "1":
                    from .router import Router

                    self.router = Router(self)
                    self.router.open()
                yield
            finally:
                if self.router:
                    self.router.close()
                    self.router = None
                if graph is not None:
                    graph.close()
                for work in self.future:
                    work.result()
                if self.queued:
                    for work in self.queued[1]:
                        work.result()
                if self.io:
                    self.io.result()
                torch.cuda.synchronize()
                self.aux = self.aux_ptrs = None
                self.buffers = self.addresses = self.used_events = None

    def send(self, layer, miss, phase, ptrs):
        if not miss:
            return []
        if len(miss) > 8 or min(miss) < 0 or max(miss) >= 256:
            raise ValueError("Invalid route")
        jobs = self.disk.reserve(layer, miss, phase)
        if self.io:
            return self.io.launch(jobs, ptrs)
        return [self.copies.submit(self.disk.fetch, j, ptrs) for j in jobs]

    def wait_jobs(self, jobs, phase):
        t = now()
        try:
            for j in jobs:
                j.result()
        except BaseException:
            self.copies.shutdown(wait=True, cancel_futures=True)
            raise
        self.stats[phase + "_load_wait"] += now() - t

    def prefill_host(self, layer, banks, sorted_x, counts):
        if os.getenv("D3_SEED", "0") == "1":
            # The first reference pass reads most experts anyway. Retain the most frequent
            # ones outside the GPU allocation, only while CPU capacity is still empty.
            glive = self.slots[layer]
            mlive = self.disk.live[layer]
            lo, hi = self.ranges[layer]
            ranked = sorted(
                (e for e, n in enumerate(counts) if n and e not in glive),
                key=counts.__getitem__,
                reverse=True,
            )
            cold = [e for e in ranked[hi - lo - len(glive) :] if e not in mlive]
            self.disk.seed = (
                set(cold[: self.disk.per_layer - len(mlive)]) if self.disk.per_layer >= 8 else set()
            )
        if self.pipes:
            return self.prefill_ring(layer, banks, sorted_x, counts)
        if self.prefill_ahead:
            used = [e for e, n in enumerate(counts) if n]
            live = self.slots[layer]
            self.pf_work = iter(
                [[e for e in used[i : i + 8] if e not in live] for i in range(0, len(used), 8)]
            )
            next(self.pf_work, None)
        return super().prefill_host(layer, banks, sorted_x, counts)

    def issue_prefill(self, group):
        layer = self.pf_layer
        lane = group % len(self.pipes)
        miss = self.pf_groups[group]
        if not miss:
            return
        # A slot is safe for CPU reuse only after the prior GPU access.
        self.used_events[lane].synchronize()
        jobs = self.disk.reserve(layer, miss, "prefill")
        transient = self.disk.base + 40 * self.disk.per_layer * self.disk.stride
        actual = [
            (l, e, i, p + (lane * 8 * self.disk.stride if p >= transient else 0), h) for l, e, i, p, h in jobs
        ]
        self.pipes[lane].launch(actual, self.addresses[lane])
        if group:
            self.stats["prefetched_blocks"] += len(miss)

    def prefill_ring(self, layer, banks, x, counts):
        active = [e for e, c in enumerate(counts) if c]
        self.pf_layer = layer
        self.pf_groups = [
            [e for e in active[i : i + 8] if e not in self.slots[layer]] for i in range(0, len(active), 8)
        ]
        self.pf_index = 0
        old = (self.scratch, self.target, self.ready)
        try:
            for i in range(min(len(self.pipes), len(self.pf_groups))):
                self.issue_prefill(i)
            out = super().prefill_host(layer, banks, x, counts)
            assert self.pf_index == len(self.pf_groups)
            return out
        finally:
            for stream in self.pipes:
                stream.result()
            self.pending = False
            self.scratch, self.target, self.ready = old

    def stage_ring(self, layer, miss):
        i = self.pf_index
        lane = i % len(self.pipes)
        self.pf_index += 1
        assert self.pf_groups[i] == miss
        if miss:
            self.wait_jobs([self.pipes[lane]], "prefill")
        next_idx = i + len(self.pipes) - 1
        if i and next_idx < len(self.pf_groups):
            self.issue_prefill(next_idx)
        self.scratch = self.buffers[lane]
        self.target = self.addresses[lane]
        self.ready = self.used_events[lane]
        if self.exact and miss:
            for b, source, target in zip(self.banks[layer], self.scratch, self.gpu_stage):
                for k, tensor in source.items():
                    n = b.rows(k) * len(miss)
                    target[k][:n].copy_(tensor[:n], non_blocking=True)
            self.mark()

    def stage(self, layer, miss, phase):
        if phase == "prefill" and self.pipes:
            return self.stage_ring(layer, miss)
        if phase != "prefill" or not self.prefill_ahead:
            return super().stage(layer, miss, phase)
        if self.queued:
            expected, jobs = self.queued
            assert expected == miss
            self.queued = None
        else:
            jobs = self.send(layer, miss, phase, self.aux_ptrs)
        self.wait_jobs(jobs, phase)
        if self.pending:
            self.ready.synchronize()
            self.pending = False
        self.scratch, self.aux = self.aux, self.scratch
        self.target, self.aux_ptrs = self.aux_ptrs, self.target
        tail = next(self.pf_work, None)
        if tail is not None:
            self.queued = (tail, self.send(layer, tail, phase, self.aux_ptrs))
            self.stats["prefetched_blocks"] += len(tail)
        if self.exact and miss:
            for bank, s, g in zip(self.banks[layer], self.scratch, self.gpu_stage):
                for k, v in s.items():
                    n = bank.rows(k) * len(miss)
                    g[k][:n].copy_(v[:n], non_blocking=True)
            self.mark()

    def read_route(self, layer, x, index):
        # Fence once for IDs, optional look-ahead and the optional CPU input.
        n = 8
        if self.host:
            self.host_x.copy_(x[0].float(), non_blocking=True)
        if self.look and layer < 39:
            pred = torch.mv(self.hints[layer], x[0]).topk(16).indices
            idx = torch.cat((index, pred))
            n = 24
        else:
            idx = index
        self.routes_cpu[:n].copy_(idx, non_blocking=True)
        self.route_event.record()
        t = now()
        self.route_event.synchronize()
        self.stats["sync_points"] += 1
        self.stats["route_wait_s"] += now() - t
        # The copy is downstream of the previous layer's kernels on the same stream.
        self.pending = False
        route = self.route_view[:8].tolist()
        self.routes.extend(route)
        return route, self.route_view[8:n].tolist()

    def prefetch(self, layer, pred):
        if not pred or self.disk.per_layer < 8:
            return
        hot = self.slots[layer]
        mem = self.disk.live[layer]
        ids = [e for e in pred[: self.cutoff] if e not in hot and e not in mem][: self.look]
        if ids:
            self.forecast = (layer, ids)
            self.stats["lookups_sent"] += len(ids)
            self.future = [
                self.copies.submit(self.disk.warm, job) for job in self.disk.reserve(layer, ids, "speculate")
            ]

    def forward(self, layer, x, topk_idx, topk_weight):
        if x.shape[0] != 1:
            if layer == 0 and self.router:
                self.router.flush()
            return self.prefill(layer, self.banks[layer], x, topk_idx, topk_weight)
        if self.router:
            return self.router.decode(layer, x, topk_idx[0], topk_weight[0])
        route, pred = self.read_route(layer, x, topk_idx[0])
        if self.future:
            t = now()
            for work in self.future:
                work.result()
            assert self.forecast[0] == layer
            self.stats["useful_lookahead"] += len(set(route) & set(self.forecast[1]))
            self.stats["prediction_wait_s"] += now() - t
            self.future = []
        live = self.slots[layer]
        scores = self.score[layer]
        if layer == 0:
            self.gain *= 1.0054299011
            if self.gain > 10000:
                for vec in self.score:
                    for k in range(256):
                        vec[k] /= self.gain
                self.gain = 1.0
        for e in route:
            scores[e] += self.gain
        missing = [e for e in route if e not in live]
        cpu = []
        jobs = []
        if self.host:
            resident = self.disk.live[layer]
            cpu = sorted((e for e in missing if e in resident), key=scores.__getitem__)[: self.host]
            for i, e in enumerate(cpu):
                resident.move_to_end(e)
                args = self.disk.pointers(layer, e, resident[e])
                jobs.append(
                    self.avx.submit(self.lib.routed, self.host_x.data_ptr(), *args, self.host_y[i].data_ptr())
                )
        miss = [e for e in missing if e not in cpu]
        # A CPU task owns its MRU block until it returns. At most 8 routed experts in a layer.
        transfers = self.send(layer, miss, "decode", self.target)
        lo, hi = self.ranges[layer]
        eligible = iter(sorted((e for e in live if e not in route), key=scores.__getitem__))
        for e in miss:
            slot = lo + len(live) if len(live) < hi - lo else live.pop(next(eligible))
            live[e] = slot
        hits = 8 - len(missing)
        self.stats["decode_misses"] += len(missing)
        self.stats["decode_hits"] += hits
        self.stats["cpu_experts"] += len(cpu)
        self.cache.reads[0] += hits
        self.cache.reads[1] += len(miss)
        self.cache.reads[2] += len(cpu)
        gpu = [e for e in route if e not in cpu]
        for i, e in enumerate(gpu):
            mid = miss.index(e) if e in miss else -1
            self.gplan[i, 0] = live[e]
            self.gplan[i, 1] = mid if self.exact else int(mid >= 0)
            self.gids[i] = max(0, mid)
        self.wait_jobs(transfers, "decode")
        if self.look:
            self.prefetch(layer + 1, pred)
        if self.exact:
            weights = []
            for j, (r, w) in enumerate(((1024, 2048), (2048, 512))):
                pool = self.cache.fields[j]
                s = self.scratch[j]
                out = torch.empty((8 * r, w), dtype=torch.bfloat16, device=x.device)
                words = r * w // 4
                self.fused(
                    grid=(words // 256, 8, 1),
                    block=(256, 1, 1),
                    args=[
                        self.plan,
                        pool["weight"],
                        pool["scale"],
                        s["weight"],
                        s["scale"],
                        out,
                        w,
                        words,
                        words // 4096,
                    ],
                    stream=torch.cuda.current_stream(),
                )
                weights.append(out)
            return off.experts_decode(x, weights[0], weights[1], topk_weight[0])
        ids = self.ids[: len(gpu)]
        gu = kernels.gemv_fp8(x.float(), ids, self.plan, self.cache.fields[0], self.scratch[0], 1024)
        gate, up = gu.chunk(2, dim=-1)
        parts = kernels.gemv_fp8(
            torch.nn.functional.silu(gate) * up, ids, self.plan, self.cache.fields[1], self.scratch[1], 2048
        )
        if cpu:
            t = now()
            for job in jobs:
                job.result()
            self.stats["cpu_tail_s"] += now() - t
            for j, e in enumerate(route):
                self.order_host[j] = -1 - cpu.index(e) if e in cpu else gpu.index(e)
            out = torch.empty_like(x)
            self.merge(
                grid=(8, 1, 1),
                block=(256, 1, 1),
                args=[parts, self.host_y, self.order, topk_weight, out],
                stream=torch.cuda.current_stream(),
            )
            return out
        return kernels.weighted_sum(parts, topk_weight[0].float())
