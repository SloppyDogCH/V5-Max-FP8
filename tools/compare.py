"""Compare PCM, codec IDs and expert order, independently of JSON receipts."""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf

def compare(a,b):
    a,b=Path(a),Path(b)
    x,rx=sf.read(a.with_suffix(".wav"),dtype="float32",always_2d=True)
    y,ry=sf.read(b.with_suffix(".wav"),dtype="float32",always_2d=True)
    u=np.load(a.with_suffix(".npy"),allow_pickle=False)
    v=np.load(b.with_suffix(".npy"),allow_pickle=False)
    r=a.with_suffix(".route").read_bytes()
    s=b.with_suffix(".route").read_bytes()
    if not len(x) or not len(y) or not r or not s or not u.size or not v.size:
        raise ValueError("An input is empty")
    return {"pcm":bool(rx==ry and x.shape==y.shape and x.tobytes()==y.tobytes()),
            "codes":bool(u.dtype==v.dtype and np.array_equal(u,v)),
            "routes":r==s, "sample_rate":ry, "samples":len(y),
            "frames":int(v.shape[-1]),"route_bytes":len(s)}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Compare two prefixes, such as run1/001 and run2/001")
    parser.add_argument("first")
    parser.add_argument("second")
    args=parser.parse_args()
    result=compare(args.first,args.second)
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if all(result[k] for k in ("pcm","codes","routes")) else 1)
