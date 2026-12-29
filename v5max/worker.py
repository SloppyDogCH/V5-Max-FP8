"""Private, one-process-per-plan GPU worker. Invoke with python -m v5max."""
import hashlib
import json
import logging
import os
import sys
from time import perf_counter as now
from .layout import MODEL, CODEC, COMFY, NODE, PROFILE
from .plan import read_plan
from .single_instance import acquire
from . import __version__
from tools.prepare import validate

if __name__ != "__main__":
    raise ImportError("Run the private worker as a module")
if not __debug__ or any(os.getenv(k) != v for k,v in PROFILE.items()):
    raise RuntimeError("Use the Alpha launcher with optimizations disabled")
_instance = acquire()
from pathlib import Path
CASES, custom_ref = read_plan(sys.argv[1])
mode = "exactbatch"
keys = list(CASES)
dest = Path(sys.argv[2]).resolve()
dest.mkdir(parents=True, exist_ok=False)
validate()
started = now()
sys.argv = [str(COMFY / "main.py"), "--offline"]
os.environ.update(CUDA_VISIBLE_DEVICES="0", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", PYTHONUTF8="1")
sys.path[:0] = [str(COMFY), str(NODE)]
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
import comfy.options

comfy.options.enable_args_parsing()
from comfy.cli_args import args
import cuda_malloc  # noqa: F401
import comfy_aimdo.control as ctl

ctl.init(simple_vram_headroom=None, nvml_pressure=not args.disable_nvml_pressure)
import torch, psutil, numpy as np, soundfile as sf
import comfy.model_management as mm
import comfy.memory_management as mem
import comfy.model_patcher as patch
import comfy.model_prefetch as pf
import comfy_aimdo.model_vbar

assert ctl.init_devices((d.index, int(args.vram_headroom * 1024**3)) for d in mm.get_all_torch_devices())
patch.CoreModelPatcher = patch.ModelPatcherDynamic
mem.aimdo_enabled = True
import comfy.audio
from drama3.loader import load_codec, load_drama3
from drama3.generate import generate
from drama3.prompt import build_prompt
from drama3.audio import tidy_clip
from drama3.codec import SAMPLE_RATE as SR

device = mm.get_torch_device()
proc = psutil.Process()
t0 = now()


def log(*a):
    print(f"{now()-t0:8.2f}", *a, flush=True)


def resources():
    return dict(
        avail_mib=psutil.virtual_memory().available // 2**20,
        ram_mib=proc.memory_info().rss // 2**20,
        vram_free_mib=torch.cuda.mem_get_info()[0] // 2**20,
        peak_torch_mib=torch.cuda.max_memory_allocated() // 2**20,
    )


def cleanup():
    pf.cleanup_prefetch_queues()
    mm.reset_cast_buffers()
    comfy_aimdo.model_vbar.vbars_reset_watermark_limits()



from . import engine

def reference(codec):
    if custom_ref is None:
        (dest/"reference.json").write_text('{"type":"unconditioned"}',encoding="utf8")
        return []
    filename, reftext = custom_ref["file"], custom_ref["text"]
    wave, rate = sf.read(filename, dtype="float32", always_2d=True)
    if not np.isfinite(wave).all() or np.abs(wave).max()<1e-5:
        raise ValueError("Empty or invalid reference")
    wav = torch.from_numpy(wave.mean(1))[None]
    if rate != SR:
        wav = comfy.audio.resample(wav, rate, SR)
    mm.load_models_gpu([codec.patcher])
    with mm.cuda_device_context(device):
        ref = codec.model.encode(tidy_clip(wav).to(device))[0].cpu()
    cleanup()
    log("reference", list(ref.shape), hashlib.sha256(ref.numpy().tobytes()).hexdigest())
    receipt = dict(engine="V5 Max Alpha",mode=mode,samples=len(wave),channels=wave.shape[1],rate=rate,
                   sha256=hashlib.sha256(filename.read_bytes()).hexdigest(),text_sha256=hashlib.sha256(reftext.encode()).hexdigest(),
                   code_sha256=hashlib.sha256(ref.numpy().tobytes()).hexdigest(),frames=ref.shape[-1])
    (dest/"reference.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    return [(reftext, ref)]


def render(codec, key, codes):
    mm.load_models_gpu([codec.patcher])
    with mm.cuda_device_context(device):
        audio = codec.model.decode(codes[None].to(device), torch.float32)[0].float().cpu().numpy()
    cleanup()
    assert np.isfinite(audio).all() and abs(audio).max() > 0.001
    sf.write(dest / (key + ".wav"), audio, SR, subtype="FLOAT")
    return dict(
        samples=len(audio),
        audio_s=len(audio) / SR,
        peak=float(abs(audio).max()),
        rms=float(np.sqrt(np.mean(audio**2))),
        wav_sha=hashlib.sha256(audio.tobytes()).hexdigest(),
    )


def save(row):
    (dest / (row["case"] + ".json")).write_text(
        json.dumps(row, indent=2, ensure_ascii=False), encoding="utf8"
    )
    log("saved",row["case"],row["audio_s"],"s",row["wav_sha"])


def batch():
    if len(set(keys)) != len(keys):
        raise ValueError("Each key must be unique")
    log("device", torch.cuda.get_device_name(), torch.__version__, resources())
    if torch.cuda.mem_get_info()[0] < 7 * 1024**3:
        raise RuntimeError("Insufficient free VRAM for Alpha. Wait for other GPU jobs to finish.")
    codec = load_codec(str(CODEC))
    refs = reference(codec)
    model = load_drama3(str(MODEL), experts_in_ram=True, pin_experts=False)
    if not model.config.fp8_experts or model.model.dtype != torch.bfloat16:
        raise RuntimeError("Unexpected model precision")
    prompts = [build_prompt(model.tokenizer, model.config, CASES[k][1], refs) for k in keys]
    caps = [max(1024,150 + 4 * len(("<|speaker:0|> " + CASES[k][1]).encode())) for k in keys]
    nrows = max(1600, max(len(p) + cap + 1 for p, cap in zip(prompts, caps)))
    engine.configure(model, mode, MODEL)
    rows = []
    torch.cuda.reset_peak_memory_stats()
    begin = now()
    if os.getenv("V3_RELEASE_CODEC", "0") == "1":
        mm.unload_model_and_clones(codec.patcher, unload_additional_models=False)
        mm.soft_empty_cache()
    store = model.experts
    try:
        mm.load_models_gpu(model.patchers())
        with model.session(nrows):
            store = model.experts
            cache = store.cache
            log("slots", cache.count, resources())
            for key, prompt, cap in zip(keys, prompts, caps):
                if rows:
                    store.start_stats()
                start = now() if rows else begin
                lang, text, seed = CASES[key]
                ticks = []
                before = cache.reads.tolist()

                def tick(i):
                    ticks.append(now())
                    if i % 32 == 0:
                        log("frame", key, i, round(ticks[-1] - start, 3), resources())

                frames = generate(model, prompt, cap, 1.0, 0, 0.9, seed, on_frame=tick)
                if store.router:
                    store.router.flush()
                cfg = model.config
                codes = frames[
                    (frames[:, 0] >= cfg.semantic_start_token_id) & (frames[:, 0] <= cfg.semantic_end_token_id),
                    1:,
                ].T.contiguous()
                hits, miss, cpu = [x - y for x, y in zip(cache.reads.tolist(), before)]
                n = codes.shape[-1]
                if not 1 < n < cap:
                    raise RuntimeError("Empty or truncated line: " + key)
                after = now()
                np.save(dest / (key + ".npy"), codes.numpy(), allow_pickle=False)
                row = dict(
                    case=key,
                    depth=store.disk.depth,
                    lang=lang,
                    text=text,
                    seed=seed,
                    mode=mode,
                    prompt_rows=len(prompt),
                    cap=cap,
                    frames=n,
                    steps=len(ticks),
                    slots=cache.count,
                    hits=hits,
                    misses=miss,
                    hit_pct=100 * hits / (hits + miss + cpu),
                    first_s=ticks[0] - start,
                    decode_s=after - ticks[0],
                    steady_ms=1000 * (ticks[-1] - ticks[5]) / (len(ticks) - 6) if len(ticks) > 6 else None,
                    gaps_ms=[round(1000 * (q - p), 4) for p, q in zip(ticks, ticks[1:])],
                    gen_s=after - start,
                    code_sha=hashlib.sha256(codes.numpy().tobytes()).hexdigest(),
                    **resources(),
                    **store.stats,
                )
                if store.disk:
                    row.update(
                        cumulative_ram_hits=store.disk.hits,
                        cumulative_ram_lookups=store.disk.access,
                        cumulative_reads=store.disk.loaded,
                    )
                (dest / (key + ".route")).write_bytes(store.routes)
                store.routes.clear()
                rows.append((row, codes))
                log("generated", key, n, row["gen_s"], row["hit_pct"], row["prefill_loaded"])
            del cache
        cleanup()
    finally:
        store.stop()
    for row, codes in rows:
        t = now()
        row.update(render(codec, row["case"], codes))
        row.update(codec_save_s=now() - t)
        row.update(elapsed_s=row["gen_s"] + row["codec_save_s"])
        row.update(rtf=row["elapsed_s"] / row["audio_s"])
        save(row)
    end = now()
    report = dict(
        mode=mode,
        total_s=end - begin,
        output_s=sum(r["audio_s"] for r, c in rows),
        engine="V5 Max", version=__version__, process_s=end-started,
        rtf=(end-begin)/sum(r["audio_s"] for r,c in rows),
        device=torch.cuda.get_device_name(), torch=str(torch.__version__),
        precision="FP8 E4M3FN / FP32 scales / BF16",
        sample_rate=SR, lines=len(rows), has_reference=bool(refs)
    )
    tmp=dest/"total.tmp"
    tmp.write_text(json.dumps(report, indent=2), encoding="utf8")
    tmp.replace(dest/"total.json")
    log("complete", report)

with torch.inference_mode():
    batch()
