"""V5 Max adapter. The UI stays on CPU. Only a separate child process uses CUDA."""
import json
from pathlib import Path
import subprocess
import tempfile
import torch
import soundfile as sf

class V5MaxAlphaTTS:
    CATEGORY="audio/V5 Max"
    RETURN_TYPES=("AUDIO",)
    FUNCTION="speak"
    DESCRIPTION="Built with Fish Audio. Local FP8 exactbatch. Use only authorized voices."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "text":("STRING",{"multiline":True,"default":"雨停了，窗台上還留著幾滴水。"}),
            "seed":("INT",{"default":12345,"min":0,"max":2**53-1,"control_after_generate":True}),
            "transcript":("STRING",{"multiline":True,"default":""})},
            "optional":{"reference":("AUDIO",)}}

    def speak(self,text,seed,transcript="",reference=None):
        root=Path(__file__).resolve().parents[5]
        local=root/".local"
        if not (root/"launcher.py").exists():
            raise RuntimeError("Use the private ComfyUI created by Install.cmd.")
        if bool(transcript.strip())!=(reference is not None):
            raise ValueError("Connect an authorized clip and enter its transcript together.")
        job={"lines":[{"text":text,"seed":seed}]}
        with tempfile.TemporaryDirectory(dir=local) as tmp:
            folder=Path(tmp)
            if reference is not None:
                a=reference["waveform"].detach().cpu()
                if a.ndim!=3 or a.shape[0]!=1:
                    raise ValueError("Supply a single audio clip.")
                sf.write(folder/"ref.wav",a[0].T.float().numpy(),reference["sample_rate"],subtype="FLOAT")
                job["reference"]={"file":"ref.wav","text":transcript}
            plan=folder/"job.json"
            plan.write_text(json.dumps(job,ensure_ascii=False),"utf8")
            result=subprocess.run([str(local/"venv/Scripts/python.exe"),"-s","-B","-X","utf8",
                "launcher.py","run",str(plan)],cwd=root,capture_output=True,encoding="utf8",errors="replace")
            if result.returncode:
                raise RuntimeError("V5 Max generation failed.\n"+result.stderr[-2000:])
            output=Path(next(line.split("=",1)[1] for line in result.stdout.splitlines() if line.startswith("V5MAX_OUTPUT=")))
            if not output.resolve().is_relative_to((local/"outputs").resolve()):
                raise RuntimeError("Output path outside Alpha")
            wave,rate=sf.read(output/"001.wav",dtype="float32",always_2d=True)
        return ({"waveform":torch.from_numpy(wave.T.copy()).unsqueeze(0),"sample_rate":rate},)

NODE_CLASS_MAPPINGS={"V5MaxAlphaTTS":V5MaxAlphaTTS}
NODE_DISPLAY_NAME_MAPPINGS={"V5MaxAlphaTTS":"V5 Max Alpha · FP8 exactbatch"}
