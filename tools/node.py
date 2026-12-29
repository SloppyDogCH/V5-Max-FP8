"""Install the optional adapter only into this checkout's private ComfyUI."""
from v5max.layout import ROOT,COMFY
import shutil

def install():
    folder=COMFY/"custom_nodes/v5max_alpha"
    if not (COMFY/"main.py").is_file() or not (COMFY/".v5-revision").is_file():
        raise FileNotFoundError("Install the pinned upstream runtime first.")
    if not folder.resolve().is_relative_to(ROOT/".local"):
        raise RuntimeError("Refusing a redirected custom_nodes path")
    folder.mkdir(exist_ok=True)
    shutil.copyfile(ROOT/"comfyui/__init__.py",folder/"__init__.py")
    print("V5 Max Alpha node installed in the private runtime.")

if __name__=="__main__":
    install()
