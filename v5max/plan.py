"""Plan validation is independent of the GPU and model downloads."""
import json
from pathlib import Path

def text(value, label):
    if type(value) is not str or not value.strip() or "\n" in value or "\r" in value:
        raise ValueError(f"{label} must be nonempty text on one line")
    return value.strip()

def read_plan(filename):
    path=Path(filename).resolve(strict=True)
    data=json.loads(path.read_text("utf-8-sig"))
    if type(data) is not dict or data.get("mode","exactbatch")!="exactbatch":
        raise ValueError("Only exactbatch is supported")
    if set(data)-{"mode","reference","lines"}:
        raise ValueError("Unknown plan field")
    lines=data.get("lines")
    if type(lines) is not list or not lines:
        raise ValueError("Provide a non-empty list of lines")
    cases={}
    for i,item in enumerate(lines,1):
        if type(item) is not dict or set(item)-{"lang","text","seed"}:
            raise ValueError(f"Invalid line {i}")
        seed=item.get("seed",12344+i)
        if type(seed) is not int or not 0<=seed<2**53:
            raise ValueError(f"Invalid seed on line {i}")
        cases[f"{i:03d}"]=(text(item.get("lang","auto"),"lang"),text(item.get("text"),f"line {i}"),seed)
    ref=data.get("reference")
    if ref is not None:
        if type(ref) is not dict or set(ref)!={"file","text"}:
            raise ValueError("Provide reference.file and reference.text together")
        transcript=text(ref["text"],"reference transcript")
        audio=(path.parent/text(ref["file"],"reference file")).resolve(strict=True)
        if not audio.is_file():
            raise ValueError("Reference must be a regular file")
        import soundfile as sf
        info=sf.info(audio)
        if not 0<info.duration<=90 or not 1<=info.channels<=2 or not 8000<=info.samplerate<=192000:
            raise ValueError("Reference must be mono or stereo, 8–192 kHz, up to 90 seconds")
        ref={"text":transcript,"file":audio}
    return cases,ref
