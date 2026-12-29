"""C++ scheduler for serial FP8 decode. Keep the original prompt and codec code paths."""

from pathlib import Path
import ctypes as ct
import time, os
import numpy as np
import torch
from drama3 import kernels, offload as off

HERE = Path(__file__).resolve().parent
U = ct.c_uint64
P = ct.c_void_p


class Router:
    def __init__(self, store):
        self.store = store
        self.replay = int(os.getenv("V3_GRAPH", "0"))
        self.split = int(os.getenv("V4_SPLIT", "0"))
        self.hot_graph = None
        self.far = int(os.environ.get("V4_FAR", "0"))
        self.async_mode = int(os.environ.get("V4_ASYNC", "0"))
        self.threshold = int(os.environ.get("V4_THRESHOLD", "60"))
        self.overlap = int(os.environ.get("V4_OVERLAP", "0"))
        if self.replay != 2 or self.far not in range(4) or not store.look:
            raise ValueError("V5 Max requires full replay and enabled prediction")
        self.inline = int(os.getenv("V4_READ", "0"))
        self.tune = int(os.environ.get("V5_TUNE", "0"))
        if self.tune >= 2 and os.getenv("V3_MAP", "0") != "1":
            raise ValueError("Host cache swap requires mapped RAM")
        define_swap = "#define V5_SWAP 1\n" if self.tune >= 2 else ""
        self.signal = int(os.getenv("V5_SIGNAL", "0"))
        self.cut = int(os.getenv("V5_CUT", "0"))
        self.variant = int(os.getenv("V5_KERNEL", "0"))
        if not self.inline or not self.split or not self.async_mode:
            raise ValueError("Use the V5 launcher settings")
        self.mail = torch.zeros(128, dtype=torch.int32, pin_memory=True)
        self.halted = torch.zeros(1, device="cuda", dtype=torch.int32)
        self.middle = None
        if self.signal:
            src = (HERE / "mailbox.cu").read_text()
            self.post = torch.cuda._compile_kernel(src, "post_route")
            self.wait = torch.cuda._compile_kernel(src, "await_stage")
        self.dev_addr = torch.zeros(32, device="cuda", dtype=torch.int64)
        self.dev_plan = torch.zeros((8, 2), device="cuda", dtype=torch.int32)
        code = (HERE / "gemv5.cu").read_text()
        self.geometry = {0: (8, 2), 1: (4, 2), 2: (8, 2), 3: (4, 1), 4: (8, 1), 5: (4, 4)}[self.variant]
        self.gemv = define_swap + code.replace(
            "#define WARPS 4", "#define WARPS %d" % self.geometry[0]
        ).replace("#define NROWS 2", "#define NROWS %d" % self.geometry[1])
        if self.variant:
            self.table = torch.cuda._compile_kernel(self.gemv, "route_table")
        from .layout import BIN
        dll = BIN / "route5.dll"
        self.lib = lib = ct.CDLL(str(dll))
        lib.open_channel.argtypes = [P, P]
        lib.open_channel.restype = ct.c_int
        lib.close_channel.argtypes = [P]
        lib.close_channel.restype = None
        lib.set_middle_graph.argtypes = [P, P]
        lib.set_middle_graph.restype = None
        lib.set_ready_graph.argtypes = [P, P]
        lib.set_ready_graph.restype = None
        if self.replay >= 2:
            lib.frame_launch.argtypes = [P] * 10

        if self.replay:
            lib.routed_launch.argtypes = [P, ct.c_int, P, P, P, P, P, P, P, P]
            self.replay_ns = U()
            self.static_graph = None
            self.signature = None
            self.capture = torch.cuda.Stream()
            with torch.cuda.stream(self.capture):
                torch.cuda.current_blas_handle()
                one = torch.ones((2, 2), device="cuda")
                torch.mm(one, one)

        lib.start_scheduler.argtypes = [ct.c_wchar_p, P]
        lib.start_scheduler.restype = P
        lib.stop_scheduler.argtypes = [P]
        lib.stop_scheduler.restype = None
        lib.start_layer.argtypes = [P, ct.c_int, ct.c_int, ct.c_int, P, P]
        lib.finish_scheduler.argtypes = [P, P, P, P, P, ct.c_size_t]
        lib.decide.argtypes = [P, ct.c_int, P, P, P, P]
        self.excl = int(os.getenv("V3_EXCLUSIVE", "1"))
        self.policy = int(os.getenv("V3_PREDICT", "1"))
        self.mapped = False
        self.handle = None
        self.active = False
        self.count = 0
        self.pool = store.disk
        self.fields = np.empty((2, 40, 256), dtype=np.int32)
        self.raw = torch.zeros(32, dtype=torch.int64, pin_memory=True)
        self.ids = torch.empty(8, dtype=torch.long, pin_memory=True)
        self.first_scratch = None
        if store.exact:
            self.unpack = torch.cuda._compile_kernel(
                define_swap + (HERE / "stage5.cu").read_text(), "stage_bf"
            )

    def open(self):
        s = self.store
        d = self.pool
        if d.per_layer < 8:
            raise RuntimeError("Not enough available RAM for V3")
        if s.host:
            raise RuntimeError("V3 scheduler requires GPU expert math")
        if (s.exact or self.replay) and os.getenv("V3_MAP", "0") == "1":
            if not s.exact:
                # Only change where the installed kernel loads an expert. Its math is unchanged.
                source = kernels.SOURCE
                a = source.index(" gemv_fp8(")
                b = source.index("\n}", a) + 2
                part = source[a:b]
                assert "host_w + id * N * K" in part and "host_s + id * scale_rows * scale_cols" in part
                part = part.replace(" gemv_fp8(", " mapped_gemv(")
                part = part.replace(
                    "const unsigned char* host_w, const float* host_s,",
                    "const unsigned long long* ptrs, int bank, int phase,",
                )
                part = part.replace("host_w + id * N * K", "(const unsigned char*)ptrs[4*e+2*bank]")
                part = part.replace(
                    "host_s + id * scale_rows * scale_cols", "(const float*)ptrs[4*e+2*bank+1]"
                )
                assert "host_w" not in part and "host_s" not in part and "int bank," in part
                part = part.replace(
                    "long long id = ids[e];",
                    "if ((phase==1 && host==2)||(phase==2 && host!=2)) return; long long id = ids[e];",
                )
                assert "phase==1" in part
                part = part.replace(
                    "int N, int K) {", "int N, int K, const int* halted) { if(*halted)return;"
                )
                assert "halted" in part
                if self.variant:
                    self.fast_kernel = torch.cuda._compile_kernel(self.gemv, "vector_moe")
                else:
                    self.fast_kernel = torch.cuda._compile_kernel(
                        source[:a] + part + source[b:], "mapped_gemv"
                    )
            rt = torch.cuda.cudart()
            self.length = d.stride * d.per_layer * 40
            if int(rt.cudaHostRegister(d.base, self.length, 2)) != 0:
                raise RuntimeError("Cannot register the host expert bank")
            self.mapped = True
            getdev = ct.WinDLL("nvcuda.dll").cuMemHostGetDevicePointer_v2
            getdev.argtypes = [ct.POINTER(U), P, ct.c_uint]
            charged = U()
            result = getdev(ct.byref(charged), d.base, 0)
            print("Host mapping checked", result, charged.value == d.base, flush=True)
            if result or not charged.value:
                raise RuntimeError("Host mapping not available")
        self.scale_bank = []
        cfg = [
            d.per_layer,
            d.base,
            d.pool.data_ptr() + d.pool.nbytes - d.base,
            self.excl,
            self.policy,
            s.look,
            s.cutoff,
            int(self.mapped),
        ]
        for l in range(40):
            for j in range(2):
                src, sz = d.scale_ptrs[l][j]
                assert sz in (256, 512)
                if self.mapped:
                    a = torch.frombuffer(d.scales[l][j], dtype=torch.uint8).pin_memory()
                    self.scale_bank.append(a)
                    a_dev = U()
                    if getdev(ct.byref(a_dev), a.data_ptr(), 0) or not a_dev.value:
                        raise RuntimeError("Unmapped scales")
                    src = a_dev.value
                cfg.extend((d.file_offsets[l][j], src))
        cfg.append(charged.value if self.mapped else d.base)
        cfg.extend([self.far, self.async_mode, self.threshold, self.overlap, self.split])
        cfg.extend([self.inline, self.signal, self.cut])
        if not self.mapped or (self.tune >= 2 and not s.exact and not self.variant):
            raise ValueError("Incompatible mapped FP8 kernel setting")
        cfg.append(self.tune)
        self.handle = self.lib.start_scheduler(str(d.path), (U * len(cfg))(*cfg))
        if not self.handle:
            raise OSError("Could not initialize native scheduler")
        print("V5 config", self.signal, self.cut, self.variant, self.geometry, flush=True)
        if self.signal and self.lib.open_channel(self.handle, self.mail.data_ptr()) != 0:
            raise RuntimeError("Cannot start CPU service thread")
        print("Native scheduler", self.excl, self.policy, s.look, s.cutoff, "mapped", self.mapped, flush=True)

    def close(self):
        if self.handle:
            if self.signal:
                self.lib.close_channel(self.handle)
            self.lib.stop_scheduler(self.handle)
            self.handle = None
        if self.replay and self.static_graph is not None:
            torch.cuda.synchronize()
            self.static_graph.reset()
            self.static_graph = None
        if self.middle is not None:
            self.middle.reset()
            self.middle = None
        if self.hot_graph is not None:
            self.hot_graph.reset()
            self.hot_graph = None
        if self.mapped:
            torch.cuda.synchronize()
            code = torch.cuda.cudart().cudaHostUnregister(self.pool.base)
            self.mapped = False
            if int(code):
                raise RuntimeError("Unable to release pinned cache")

    def seed(self):
        s = self.store
        self.fields.fill(-1)
        for l in range(40):
            for e, g in s.slots[l].items():
                self.fields[0, l, e] = g
            for e, m in self.pool.live[l].items():
                self.fields[1, l, e] = m
            status = self.lib.start_layer(
                self.handle, l, *s.ranges[l], self.fields[0, l].ctypes.data, self.fields[1, l].ctypes.data
            )
            if status:
                raise ValueError(("invalid placement", l, status))
        if self.first_scratch is None:
            self.first_scratch = s.target[0]
        if self.first_scratch != s.target[0]:
            torch.cuda.synchronize()
            s.scratch, s.aux = s.aux, s.scratch
            s.target, s.aux_ptrs = s.aux_ptrs, s.target
        self.target = (U * 4)(*s.target)
        self.active = True
        if self.replay:
            self.replay_ns.value = 0
        self.count = 0

    def flush(self):
        if not self.active:
            return
        s = self.store
        buf = (ct.c_uint8 * (self.count * 8))()
        counts = (U * 21)()
        n = self.lib.finish_scheduler(
            self.handle, self.fields[0].ctypes.data, self.fields[1].ctypes.data, counts, buf, len(buf)
        )
        if n != len(buf):
            raise RuntimeError(("invalid route count", n, len(buf)))
        s.routes.extend(bytes(buf))
        (
            layers,
            hits,
            mem,
            ssd,
            spec,
            used,
            demote,
            promote,
            dup,
            maxdup,
            waitns,
            specns,
            far_sent,
            far_used,
            async_layers,
            async_frames,
            cpu_ns,
            down_ns,
            gate_reads,
            down_reads,
            signals,
        ) = list(counts)
        assert layers == self.count and hits + mem + ssd == layers * 8
        self.pool.access += mem + ssd
        self.pool.hits += mem
        self.pool.loaded += ssd + spec
        s.cache.reads[0] += hits
        s.cache.reads[1] += mem + ssd
        diffs = dict(
            decode_hits=hits,
            decode_misses=mem + ssd,
            lookups_sent=spec,
            useful_lookahead=used,
            decode_load_wait=waitns / 1e9,
            prediction_wait_s=specns / 1e9,
            far_sent=far_sent,
            far_used=far_used,
            near_sent=spec - far_sent,
            near_used=used - far_used,
            async_layers=async_layers,
            async_frames=async_frames,
            callback_s=cpu_ns / 1e9,
            down_wait_s=down_ns / 1e9,
            gate_reads=gate_reads,
            down_reads=down_reads,
            signals=signals,
            ram_only=mem,
            demand_disk=ssd,
            cache_writes=promote,
            duplicate_sum=dup,
            layer_calls=layers,
        )
        for k, v in diffs.items():
            s.stats[k] = s.stats.get(k, 0) + v
        s.stats["max_duplicates"] = max(s.stats.get("max_duplicates", 0), maxdup)
        if self.replay:
            s.stats["route_wait_s"] += self.replay_ns.value / 1e9
            s.stats["expert_graph_replays"] = s.stats.get("expert_graph_replays", 0) + layers
        s.stats.update(signal=self.signal, cut=self.cut, variant=self.variant, tune=self.tune)
        s.stats["inline_io"] = self.inline
        s.stats["split"] = self.split
        s.stats["exclusive"] = self.excl
        s.stats["online_predictor"] = self.policy
        s.stats["mapped"] = self.mapped
        s.stats["ram_slots"] = self.pool.per_layer * 40
        for l in range(40):
            s.slots[l] = {e: int(slot) for e, slot in enumerate(self.fields[0, l]) if slot >= 0}
            live = self.pool.live[l]
            live.clear()
            live.update((e, int(slot)) for e, slot in enumerate(self.fields[1, l]) if slot >= 0)
            if self.excl and set(live) & s.slots[l].keys():
                raise AssertionError("duplicate assignment")
        s.stats.update(
            far_budget=self.far, async_mode=self.async_mode, threshold=self.threshold, overlap=self.overlap
        )
        self.active = False

    def decode(self, layer, x, idx, w):
        s = self.store
        if not self.active:
            self.seed()
        n = 8
        if s.look and layer < 39:
            pred = torch.mv(s.hints[layer], x[0]).topk(16).indices
            idx = torch.cat((idx, pred))
            n = 24
        s.routes_cpu[:n].copy_(idx, non_blocking=True)
        s.route_event.record()
        t = time.perf_counter()
        s.route_event.synchronize()
        s.stats["route_wait_s"] += time.perf_counter() - t
        s.stats["sync_points"] += 1
        s.pending = False
        err = self.lib.decide(
            self.handle, layer, s.routes_cpu.data_ptr(), s.plan.data_ptr(), self.raw.data_ptr(), self.target
        )
        if err:
            raise RuntimeError(("scheduler", layer, err))
        self.count += 1
        if not s.exact:
            self.ids.numpy()[:] = np.maximum(0, s.gplan[:, 1])
            s.gplan[:, 1] = s.gplan[:, 1] >= 0
        return self.emit(x, w)

    def emit(self, x, w, phase=0):
        s = self.store
        if s.exact:
            weights = list(self.static_weights)
            for j, (r, width) in enumerate(((1024, 2048), (2048, 512))):
                if phase == 3 and j == 1 or phase == 4 and j == 0:
                    continue
                pool = s.cache.fields[j]
                host = s.scratch[j]
                out = (
                    self.static_weights[j]
                    if self.replay
                    else torch.empty((8 * r, width), dtype=x.dtype, device=x.device)
                )
                words = r * width // 4
                self.unpack(
                    grid=(words // 256, 8, 1),
                    block=(256, 1, 1),
                    args=[
                        self.dev_plan if self.variant else s.plan,
                        self.dev_addr if self.variant else self.raw,
                        int(self.mapped),
                        j,
                        min(2, phase),
                        pool["weight"],
                        pool["scale"],
                        host["weight"],
                        host["scale"],
                        out,
                        width,
                        words,
                        words // 4096,
                        self.halted,
                    ],
                    stream=torch.cuda.current_stream(),
                )
                weights[j] = out
            if phase == 1:
                return
            if self.replay and phase != 4:
                torch.mm(x, weights[0].T, out=self.gu)
                gate, up = self.gu.view(8, 1024).chunk(2, -1)
                torch.ops.aten.silu.out(gate, out=self.hidden)
                self.hidden.mul_(up)
                if phase == 3:
                    return
            if self.replay:
                torch.mm(self.hidden, weights[1].T, out=self.down)
                diag = self.down.view(8, 8, -1).diagonal(dim1=0, dim2=1).T
                self.bweight.copy_(w)
                torch.mul(diag, self.bweight[:, None], out=self.weighted)
                torch.sum(self.weighted, dim=0, keepdim=True, out=self.result)
                return self.result
            return off.experts_decode(x, weights[0], weights[1], w)
        if self.replay:
            self.fp.copy_(x)
            for j, (rows, width, inp, out) in enumerate(
                ((1024, 2048, self.fp, self.gu), (2048, 512, self.hidden, self.down))
            ):
                if phase == 3 and j == 1 or phase == 4 and j == 0:
                    continue
                pool, host = s.cache.fields[j], s.scratch[j]
                common = [
                    inp,
                    inp.shape[0],
                    self.ids,
                    self.dev_plan if self.variant else s.plan,
                    pool["weight"],
                    pool["scale"],
                ]
                if self.mapped:
                    self.fast_kernel(
                        grid=(rows // (self.geometry[0] * self.geometry[1]), 8, 1),
                        block=(32 * self.geometry[0], 1, 1),
                        args=common
                        + [
                            self.dev_addr if self.variant else self.raw,
                            j,
                            min(2, phase),
                            out,
                            rows,
                            width,
                            self.halted,
                        ],
                        shared_mem=4 * width,
                        stream=torch.cuda.current_stream(),
                    )
                else:
                    kernels._launch(
                        "gemv_fp8",
                        x.device,
                        (rows // 16, 8, 1),
                        (256, 1, 1),
                        common + [host["weight"], host["scale"], out, rows, width],
                        shared_mem=4 * width,
                    )
                if j == 0:
                    gate, up = self.gu.chunk(2, -1)
                    torch.ops.aten.silu.out(gate, out=self.hidden)
                    self.hidden.mul_(up)
            if phase in (1, 3):
                return
            kernels._launch(
                "weighted_sum", x.device, (8, 1, 1), (256, 1, 1), [self.down, w, 8, 2048, self.result]
            )
            return self.result
        gu = kernels.gemv_fp8(x.float(), self.ids, s.plan, s.cache.fields[0], s.scratch[0], 1024)
        gate, up = gu.chunk(2, dim=-1)
        pieces = kernels.gemv_fp8(
            torch.nn.functional.silu(gate) * up, self.ids, s.plan, s.cache.fields[1], s.scratch[1], 2048
        )
        return kernels.weighted_sum(pieces, w.float())

    def allocate(self, dense):
        x = dense.flat
        self.result = torch.empty_like(x)
        if self.store.exact:
            self.static_weights = [x.new_empty((8 * 1024, 2048)), x.new_empty((8 * 2048, 512))]
            self.gu = x.new_empty((1, 8192))
            self.hidden = x.new_empty((8, 512))
            self.down = x.new_empty((8, 8 * 2048))
            self.weighted = x.new_empty((8, 2048))
            self.bweight = x.new_empty(8)
        else:
            self.fp = x.new_empty((1, 2048), dtype=torch.float32)
            self.gu = self.fp.new_zeros((8, 1024))
            self.hidden = self.fp.new_empty((8, 512))
            self.down = self.fp.new_empty((8, 2048))

    def project(self, layer, x, index):
        s = self.store
        if s.look and layer < 39:
            logits = torch.mv(s.hints[layer], x[0]).reshape(-1, 256)
            pred = logits.topk(16, dim=-1).indices.reshape(-1)
            index = torch.cat((index, pred))
        s.routes_cpu[: len(index)].copy_(index, non_blocking=True)
        if self.signal:
            self.post(
                grid=(1, 1, 1),
                block=(1, 1, 1),
                args=[self.mail, self.halted, layer],
                stream=torch.cuda.current_stream(),
            )

    def dispatch(self, layer, dense):
        s = self.store
        if not self.active:
            self.seed()
        # A prompt alternates the pinned scratch buffers. Never replay stale addresses.
        sig = (dense.flat.data_ptr(), dense.weight.data_ptr(), *s.target)
        stream = torch.cuda.current_stream()
        if self.signature != sig:
            torch.cuda.synchronize()
            if self.static_graph is not None:
                self.static_graph.reset()
            self.static_graph = None
            if not hasattr(self, "result"):
                self.allocate(dense)

            def record(phase):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.stream(self.capture):
                    g.capture_begin(capture_error_mode="thread_local")
                    try:
                        if self.signal:
                            flag = {1: 1, 2: 2, 3: 2, 4: 3}[phase]
                            self.wait(
                                grid=(1, 1, 1),
                                block=(1, 1, 1),
                                args=[self.mail, self.halted, flag],
                                stream=torch.cuda.current_stream(),
                            )
                        if phase == 1 and self.variant:
                            self.table(
                                grid=(1, 1, 1),
                                block=(32, 1, 1),
                                args=[s.plan, self.raw, self.dev_plan, self.dev_addr, self.halted],
                                stream=torch.cuda.current_stream(),
                            )
                        self.emit(dense.flat, dense.weight[0], phase)
                        if phase in (2, 4):
                            self.result.add_(dense.shared)
                            dense.x.add_((self.result).view_as(dense.x))
                    finally:
                        g.capture_end()
                return g

            self.hot_graph = record(1)
            self.lib.set_ready_graph(self.handle, self.hot_graph.raw_cuda_graph_exec())
            if self.cut:
                self.middle = record(3)
                self.lib.set_middle_graph(self.handle, self.middle.raw_cuda_graph_exec())
            self.static_graph = record(4 if self.cut else 2)
            self.exec_ptr = self.static_graph.raw_cuda_graph_exec()
            self.signature = sig
        err = self.lib.routed_launch(
            self.handle,
            layer,
            s.routes_cpu.data_ptr(),
            s.plan.data_ptr(),
            self.raw.data_ptr(),
            self.target,
            stream.cuda_stream,
            self.exec_ptr,
            None if s.exact else self.ids.data_ptr(),
            ct.byref(self.replay_ns),
        )
        if err:
            raise RuntimeError(("routed launch failed", layer, err))
        s.stats["sync_points"] += 1
        self.count += 1
        s.pending = False

    def whole_frame(self, dense, layers, caches, device):
        from comfy_aimdo.model_vbar import vbar_fault, vbar_unpin, vbar_signature_compare

        if not self.active or self.static_graph is None or len(layers) != 40:
            return False
        graphs = [getattr(block, "_comfy_graph", None) for block in layers]
        if not all(graphs):
            return False
        # Honor the model manager's lifetime and signature checks. If even one
        # mapping changed, the normal per-layer path refreshes all stale graphs.
        acquired = []
        try:
            for block, g in zip(layers, graphs):
                sig = vbar_fault(block._v_block)
                if sig is None:
                    return False
                acquired.append(block._v_block)
                if not vbar_signature_compare(sig, g["signature"]):
                    return False
            s = self.store
            for cache in caches:
                cache.prepare(1)
            ptrs = (P * 40)(*(g["graph"].raw_cuda_graph_exec() for g in graphs))
            err = self.lib.frame_launch(
                self.handle,
                s.routes_cpu.data_ptr(),
                s.plan.data_ptr(),
                self.raw.data_ptr(),
                self.target,
                torch.cuda.current_stream(device).cuda_stream,
                ptrs,
                self.exec_ptr,
                None if s.exact else self.ids.data_ptr(),
                ct.byref(self.replay_ns),
            )
            if err:
                torch.cuda.synchronize()
                if err in (-50, -51, -52):
                    raise RuntimeError(f"CPU/GPU route wait failed ({err}). Close competing disk/GPU jobs and retry the complete plan.")
                raise RuntimeError(("frame replay", err))
            for cache in caches:
                cache.advance(1)
            self.count += 40
            s.stats["sync_points"] += 1 if self.async_mode else 41
            s.stats["graph_steps"] += 40
            s.stats["native_frames"] = s.stats.get("native_frames", 0) + 1
            record = s.stats.setdefault("graphs_per_layer", [0] * 40)
            for l in range(40):
                record[l] += 1
            return True
        finally:
            for block in acquired:
                vbar_unpin(block)
