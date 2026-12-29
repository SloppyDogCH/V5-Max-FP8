"""CLI and subprocess boundary shared with the optional ComfyUI adapter."""
import argparse
import ctypes
import datetime
import json
import subprocess
import sys
from pathlib import Path

from . import __version__
from .layout import ROOT, LOCAL, OUTPUT, BIN, COMFY, NODE, isolated_env
from .plan import read_plan
from tools.prepare import validate

def check_runtime():
    if sys.platform!="win32" or sys.version_info[:2]!=(3,13):
        raise RuntimeError("Use Windows x64 and CPython 3.13")
    if Path(sys.prefix).resolve() != (LOCAL/"venv").resolve():
        raise RuntimeError("Use the isolated .local/venv interpreter created by Install.cmd")
    for item in (COMFY/"comfy/model_management.py",NODE/"drama3/loader.py",BIN/"stream4.dll",BIN/"route5.dll"):
        if not item.is_file():
            raise FileNotFoundError(f"Missing {item.name}. Run Install.cmd first.")
    if not ctypes.windll.kernel32.IsProcessorFeaturePresent(40):
        raise RuntimeError("The native code requires AVX2")
    for dll,fn in [("stream4.dll","stream_open"),("route5.dll","open_channel")]:
        getattr(ctypes.CDLL(str(BIN/dll)),fn)
    validate()

def generate(plan):
    cases,ref=read_plan(plan)
    check_runtime()
    dest=OUTPUT/datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    print("Output:",dest,flush=True)
    subprocess.run([sys.executable,"-s","-B","-u","-m","v5max.worker",str(plan.resolve()),str(dest)],
                   cwd=ROOT,env=isolated_env(),check=True)
    if not (dest/"total.json").is_file():
        raise RuntimeError("Incomplete output")
    print("V5MAX_OUTPUT="+str(dest),flush=True)
    return dest

def main():
    p=argparse.ArgumentParser(description="V5 Max · FP8 exactbatch · Built with Fish Audio")
    p.add_argument("--version",action="version",version=__version__)
    sub=p.add_subparsers(dest="action",required=True)
    for name in ("run","validate"):
        cmd=sub.add_parser(name)
        cmd.add_argument("plan",type=Path,nargs="?",default=ROOT/"examples/tts.json")
    sub.add_parser("doctor")
    sub.add_parser("verify")
    args=p.parse_args()
    if args.action=="doctor":
        check_runtime()
        import importlib.metadata as md
        for item in ("torch","comfy-aimdo","comfy-kitchen","soundfile"):
            print(item,md.version(item))
        subprocess.run(["nvidia-smi","--query-gpu=name,memory.free,memory.total,driver_version","--format=csv"],check=True)
        print("Alpha offline files, DLLs and weight receipts OK. GPU inference is a separate test.")
    elif args.action=="verify":
        subprocess.run([sys.executable,"-s","-B","-u","-m","tools.prepare","verify"],cwd=ROOT,check=True)
    elif args.action=="validate":
        cases,ref=read_plan(args.plan)
        print(json.dumps({"mode":"exactbatch","lines":len(cases),"reference":bool(ref)}))
    else:
        generate(args.plan)

if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError) as e:
        print(f"V5 Max: {e}",file=sys.stderr)
        raise SystemExit(1)
