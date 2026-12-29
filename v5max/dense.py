"""Capture only the dense computation on one frame. Expert choices are resolved after replay."""

import torch
import comfy.model_prefetch as pf
from comfy.ldm.modules.attention import optimized_attention_for_device
from comfy.text_encoders.llama import rope_matrix
from drama3 import kernels


class DenseGraph:
    def __init__(self, backbone, store, device):
        self.trunk = backbone
        self.store = store
        self.old = backbone._segment
        self.x, self.rope = backbone.init_decode_buffers(1, device, torch.bfloat16)
        self.flat = torch.empty_like(self.x[0])
        self.shared = torch.empty_like(self.flat)
        self.index = torch.empty((1, 8), device=device, dtype=torch.long)
        self.weight = torch.empty((1, 8), device=device, dtype=torch.float32)
        self.trunk._segment = self

    def close(self):
        del self.trunk._segment

    def __call__(self, x, layers, caches, device, past_len, decode_buffers, after_layer, ahead, positions):
        if x.shape[1] != 1 or x.shape[0] != 1 or after_layer is not None or positions is not None:
            return self.old(
                x, layers, caches, device, past_len, decode_buffers, after_layer, ahead, positions
            )
        pos = torch.arange(past_len, past_len + 1, device=device).unsqueeze(0)
        self.rope.copy_(rope_matrix(self.trunk.compute_freqs_cis(pos, device)))
        self.x.copy_(x)
        delegate = self.store.router
        if delegate and delegate.replay >= 2 and delegate.whole_frame(self, layers, caches, device):
            return self.x
        attn = optimized_attention_for_device(device, mask=False, small_input=True)
        queue = pf.make_prefetch_queue(list(layers), device, {"prefetch_dynamic_vbars": True})
        router = self.store.router
        replay = router is not None and router.replay
        for i, (block, c) in enumerate(zip(layers, caches)):
            c.prepare(1)

            def core(block=block, c=c, i=i):
                u = block.input_layernorm(self.x)
                if block.layer_type == "linear_attention":
                    h = block.linear_attn(u, past_key_value=c)[0]
                else:
                    h = block.self_attn(
                        u,
                        attention_mask=None,
                        freqs_cis=self.rope,
                        optimized_attention=attn,
                        past_key_value=c,
                    )[0]
                self.x.add_(h)
                z = block.post_attention_layernorm(self.x).reshape(1, -1)
                mlp = block.mlp
                ids, w = kernels.route(mlp.gate(z), 8)
                self.index.copy_(ids)
                self.weight.copy_(w)
                self.flat.copy_(z)
                if replay:
                    router.project(i, z, ids[0])
                self.shared.copy_(torch.sigmoid(mlp.shared_expert_gate(z)) * mlp.shared_expert(z))

            pf.prefetch_queue_pop(
                queue, device, block, x.dtype, core=core, enable_graph=True, malloc_scope="block"
            )
            if getattr(block, "_comfy_graph", None) is not None:
                self.store.stats["graph_steps"] += 1
                record = self.store.stats.setdefault("graphs_per_layer", [0] * 40)
                record[i] += 1
            c.advance(1)
            # Expert allocations must not survive the captured block's allocator scope.
            with pf.pause_malloc_graph():
                if replay:
                    router.dispatch(i, self)
                else:
                    parts = self.store.forward(i, self.flat, self.index, self.weight)
                    self.x.add_((parts + self.shared).view_as(self.x))
                    del parts
        pf.prefetch_queue_pop(queue, device, None, malloc_scope="block")
        return self.x
