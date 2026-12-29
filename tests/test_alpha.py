import json, tempfile, unittest, os
from pathlib import Path
from unittest.mock import patch
import soundfile as sf
import numpy as np
from v5max.plan import read_plan
from v5max.layout import ROOT, LOCAL, MODEL, CODEC, BIN, CACHE, OUTPUT, isolated_env
from v5max.pack_experts import WEIGHTS,SCALE_TOTAL,header
from tools.compare import compare
from tools.prepare import check,replace_once,OFFICIAL
from io import BytesIO

class Alpha(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory(prefix="alpha 文字 ")
        self.addCleanup(t.cleanup)
        self.folder=Path(t.name)
        self.plan=self.folder/"job.json"
        self.text={"lines":[{"text":"Hello"}]}

    def read(self,data):
        self.plan.write_text(json.dumps(data,ensure_ascii=False),"utf-8-sig")
        return read_plan(self.plan)

    def test_no_private_default(self):
        cases,ref=read_plan(ROOT/"examples/tts.json")
        self.assertIsNone(ref)
        self.assertEqual(len(cases),2)
        self.assertEqual(cases["001"][2],12345)

    def test_invalid_input(self):
        for job in ([],{},{"mode":"fast",**self.text},{"lines":[]},{"lines":[{}]},
                    {"reference":"preset",**self.text},{"reference":{"file":"x"},**self.text},
                    {"lines":[{"text":"  "}]},{"lines":[{"text":"a\nb"}]},
                    {"lines":[{"text":"a","seed":True}]},{"lines":[{"text":"a","seed":-2}]},
                    {"lines":[{"text":"a","seed":2**53}]},{"models":{},**self.text}):
            with self.subTest(job=job), self.assertRaises(ValueError):
                self.read(job)

    def test_long_custom_reference(self):
        audio=self.folder/"我的參考.wav"
        sf.write(audio,np.zeros(8000*66),8000)
        cases,ref=self.read({**self.text,"reference":{"file":audio.name,"text":" example "}})
        self.assertEqual(ref,{"file":audio,"text":"example"})

    def test_oversize_or_missing(self):
        audio=self.folder/"missing.wav"
        job={**self.text,"reference":{"file":audio.name,"text":"a"}}
        with self.assertRaises(FileNotFoundError):
            self.read(job)
        sf.write(audio,np.zeros(8000*91),8000)
        with self.assertRaises(ValueError):
            self.read(job)

    def test_profile(self):
        with patch.dict(os.environ,{"V3_GPU_MIB":"10","D3_CPU":"1","PYTHONPATH":"external"}):
            env=isolated_env()
            self.assertEqual(env["V3_GPU_MIB"],"2472")
            self.assertEqual(env["V5_DEPTH"],"3")
            self.assertEqual(env["D3_CPU"],"0")
            self.assertNotIn("PYTHONPATH",env)
            self.assertEqual(os.environ["D3_CPU"],"1")

    def test_paths(self):
        for path in (MODEL,CODEC,BIN,CACHE,OUTPUT):
            self.assertTrue(path.resolve().is_relative_to(LOCAL))

    def test_pins_and_geometry(self):
        self.assertEqual(len([f for f in OFFICIAL["files"] if f.startswith("model-")]),15)
        self.assertEqual(WEIGHTS+SCALE_TOTAL,32220119040)
        with self.assertRaises((KeyError,ValueError)):
            header(BytesIO((2).to_bytes(8,"little")+b"{}"))

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            replace_once("abcabc","abc","q")
        with self.assertRaises(ValueError):
            check(ROOT/"examples/tts.json","bad")

    def test_actual_arrays(self):
        a,b=self.folder/"a",self.folder/"b"
        for p in (a,b):
            sf.write(p.with_suffix(".wav"),np.ones(12,dtype="float32"),44100,subtype="FLOAT")
            np.save(p.with_suffix(".npy"),np.ones((10,3),dtype=np.int64))
            p.with_suffix(".route").write_bytes(b"abcd")
        self.assertTrue(compare(a,b)["pcm"])
        b.with_suffix(".route").write_bytes(b"abce")
        self.assertFalse(compare(a,b)["routes"])
        np.save(b.with_suffix(".npy"),np.zeros((10,3),dtype=np.int64))
        self.assertFalse(compare(a,b)["codes"])
        sf.write(b.with_suffix(".wav"),np.zeros(12,dtype="float32"),44100)
        self.assertFalse(compare(a,b)["pcm"])
