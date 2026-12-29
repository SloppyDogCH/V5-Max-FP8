"""Fetch pinned dependencies, validate official files and build local FP8 assets."""
import argparse
import os
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

from v5max.layout import ROOT, LOCAL, UP, COMFY, NODE, MODEL, CODEC, MODELS, CACHE, isolated_env
from v5max.pack_experts import SHA, PACK, REPORT, WEIGHTS, SCALE_TOTAL

DEPS = [
    ("comfy", COMFY, "Comfy-Org/ComfyUI", "cab5f4e13b83c58482cd514afb22ca925e117638",
     "e1403ed0deb9e3ef65626db1228dcf7db08810fded9a88a86eb6418063acda04"),
    ("node", NODE, "PedroMarinhoDev/ComfyUI-Drama3", "cb44d7cbbe80f51611153579df58da69ee9dc01f",
     "49e04f118b11586818245f5cf81afd728f73df3302dd2b530a6e957697596ac6"),
]
OFFICIAL = json.loads((ROOT / "tools/model.json").read_text("utf8"))
PACK_SHA = "9ee03bccad57fa0f3d2b837dc1e1d74f94e82d137e13c3c4004308aeb44dfc11"

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def check(path, expected, size=None):
    if (size is not None and path.stat().st_size != size) or sha(path) != expected:
        raise ValueError(f"Integrity check failed for {path.name}. Check the pinned revision.")

def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError("Upstream source does not match this Alpha")
    return text.replace(before, after)

def adapt(node):
    # Local-only changes against the pinned revision. Never search for an external installation.
    loader = node / "drama3/loader.py"
    s = replace_once(loader.read_text("utf8"), "Drama3Model(config, device=offload_device,", 
                     'Drama3Model(config, device=torch.device("meta"),')
    s = replace_once(s, "assign=patcher.is_dynamic()", "assign=True")
    loader.write_text("# Modified for V5 Max 0.1.0-alpha.1 (2026-12-29). Meta allocation and direct assignment.\n"+s, "utf8")
    convert = node / "tools/convert.py"
    s = replace_once(convert.read_text("utf8"), "import torch\n",'''import torch
from streaming_safetensors import StreamingTensors
import comfy_aimdo.control
if not comfy_aimdo.control.init():
    raise RuntimeError("ComfyUI read-only mapping unavailable")
torch.set_num_threads(4)
from comfy.utils import load_safetensors
''')
    s = replace_once(s, 'self.handles[shard] = safe_open(self.dir / shard, framework="pt", device="cpu")',
                     'self.handles[shard], _ = load_safetensors(str(self.dir / shard))')
    s = replace_once(s, 'return self.handles[shard].get_tensor(name)', 'return self.handles[shard][name]')
    s = replace_once(s, 'out = {}\n    started =', 'out = StreamingTensors(args.out)\n    started =')
    s = replace_once(s, 'def write(tensors, path, metadata):', '''def write(tensors, path, metadata):
    if isinstance(tensors, StreamingTensors):
        tensors.finish(metadata)
        return''')
    convert.write_text("# Modified for V5 Max 0.1.0-alpha.1 (2026-12-29). Mapped input, streaming output.\n"+s, "utf8")
    shutil.copyfile(ROOT / "tools/streaming_safetensors.py",convert.with_name("streaming_safetensors.py"))

def upstream(archives):
    UP.mkdir(parents=True,exist_ok=True)
    for key, target, project, commit, digest in DEPS:
        if target.exists():
            if (target / ".v5-revision").read_text("utf8").strip() != commit:
                raise ValueError("Another dependency revision already exists")
            continue
        with tempfile.TemporaryDirectory(dir=UP) as work:
            zip_path = (archives or Path(work)) / (key+".zip")
            if not archives:
                url = f"https://codeload.github.com/{project}/zip/{commit}"
                with urllib.request.urlopen(url,timeout=120) as r, zip_path.open("xb") as dest:
                    shutil.copyfileobj(r,dest)
            check(zip_path,digest)
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(work)
            folder = Path(work) / (project.split("/")[1]+"-"+commit)
            if target == NODE:
                adapt(folder)
            (folder / ".v5-revision").write_text(commit, "utf8")
            folder.rename(target)
            print("Ready",project,commit)

def verify_source(source):
    for name, info in OFFICIAL["files"].items():
        print("Checking",name,flush=True)
        check(source / name,info["sha256"],info["bytes"])

def get_source():
    os.environ.update(HF_HOME=str(LOCAL/"hf"),HF_HUB_DISABLE_TELEMETRY="1")
    from huggingface_hub import hf_hub_download
    path = LOCAL / "original"
    for name in OFFICIAL["files"]:
        hf_hub_download(repo_id=OFFICIAL["repo"],filename=name,revision=OFFICIAL["revision"],local_dir=path)
    return path

def invoke(*args, env=None):
    subprocess.run([sys.executable,"-s","-B","-u",*args],cwd=ROOT,env=env or isolated_env(),check=True)

def convert(source):
    verify_source(source)
    MODELS.mkdir(parents=True,exist_ok=True)
    env = isolated_env()
    env["PYTHONPATH"] = str(COMFY)
    if CODEC.exists():
        receipt=MODELS/"verified.json"
        known="90e21f45f8a12e0234c2453b7ad0ff78945e73fad68b26cc5cd1a796e526c6ec"
        if receipt.exists():
            known=json.loads(receipt.read_text("utf8"))["codec_sha256"]
        check(CODEC,known)
    for kind,input_file,output in (("model",source,MODEL),("codec",source/"codec.pth",CODEC)):
        if not output.exists():
            if output.with_suffix(".safetensors.part").exists():
                raise FileExistsError(f"Inspect interrupted conversion of {output.name} before retrying.")
            invoke(NODE/"tools/convert.py",kind,input_file,output,"--format","fp8","--dense","bf16","--device","cpu",env=env)
    check(MODEL,SHA)
    if not 1_500_000_000 < CODEC.stat().st_size < 1_600_000_000:
        raise ValueError("Codec has an unexpected size")
    report = {"revision":OFFICIAL["revision"],"model_sha256":SHA,"codec_sha256":sha(CODEC),
              "model_mtime":MODEL.stat().st_mtime_ns, "codec_mtime":CODEC.stat().st_mtime_ns}
    (MODELS/"verified.json").write_text(json.dumps(report,indent=2),"utf8")
    print(report,flush=True)

def validate():
    r=json.loads((MODELS/"verified.json").read_text("utf8"))
    m=json.loads(REPORT.read_text("utf8"))
    if not (r["revision"]==OFFICIAL["revision"] and r["model_sha256"]==m["source_sha256"]==SHA
            and r["model_mtime"]==m["source_stamp"]==MODEL.stat().st_mtime_ns
            and r["codec_mtime"]==CODEC.stat().st_mtime_ns and m["source_bytes"]==MODEL.stat().st_size
            and m["pack_stamp"]==PACK.stat().st_mtime_ns and m["all_bytes_identical"]
            and m["sha256"]==PACK_SHA and PACK.stat().st_size==WEIGHTS+SCALE_TOTAL):
        raise ValueError("Model or cache changed. Run Run.cmd verify")
    return r

def main():
    p=argparse.ArgumentParser()
    p.add_argument("step",choices=["upstream","convert","pack","verify","all"])
    p.add_argument("--archives",type=Path,help="Offline folder containing node.zip and comfy.zip")
    source=p.add_mutually_exclusive_group()
    source.add_argument("--source",type=Path,help="Original checkpoint folder. Read only.")
    source.add_argument("--download",action="store_true",help="Fetch official files after reviewing the Fish Audio license")
    args=p.parse_args()
    LOCAL.mkdir(exist_ok=True)
    if args.step in ("all","upstream"):
        upstream(args.archives)
    if args.step in ("all","convert"):
        required = (0 if MODEL.exists() else 38_582_507_776) + (0 if CODEC.exists() else 1_565_647_484)
        if args.step=="all" and not PACK.exists():
            required+=WEIGHTS+SCALE_TOTAL
        if args.download:
            required+=sum(f["bytes"] for f in OFFICIAL["files"].values())
        if shutil.disk_usage(LOCAL).free < required+2**31:
            raise OSError("Not enough space for the requested conversion and cache")
        if not args.download and not args.source:
            p.error("Use --source FOLDER or --download")
        convert(get_source() if args.download else args.source.resolve(strict=True))
    if args.step in ("all","pack","verify"):
        if args.step=="verify":
            receipt=json.loads((MODELS/"verified.json").read_text("utf8"))
            check(CODEC,receipt["codec_sha256"])
            check(MODEL,SHA)
            receipt.update(codec_mtime=CODEC.stat().st_mtime_ns,model_mtime=MODEL.stat().st_mtime_ns)
            (MODELS/"verified.json").write_text(json.dumps(receipt,indent=2),"utf8")
        invoke("-m","v5max.pack_experts",*(["--verify"] if PACK.exists() else []))
        validate()
        print("All 10,240 experts and their scales passed verification.")

if __name__=="__main__":
    main()
