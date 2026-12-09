"""Pack the code for Colab: colab/upload_to_drive/VocalMorph_colab.zip (+ the notebook).

Only code and the built page go in: no .env (keys go in Colab Secrets), no models, no jobs.
Run make_colab_bundle.bat after any change to the code, then upload the zip to Drive again.
"""
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "colab" / "upload_to_drive"
FILES = ["dubbing/api.py", "dubbing/dub.py", "dubbing/chunks.py", "colab/colab_server.py",
         "voice_studio/__init__.py", "voice_studio/api.py",
         "clipping/__init__.py", "clipping/api.py", "clipping/clipper.py", "clipping/xdub.py",
         "clipping/langs.py", "clipping/face.py",
         "clipping/models/face_detection_yunet_2023mar.onnx"]   # face-following crop (MIT, opencv_zoo)

OUT.mkdir(exist_ok=True)
dist = ROOT / "frontend" / "dist"
assert (dist / "index.html").exists(), "frontend/dist is missing: run npm run build in frontend first"
with zipfile.ZipFile(OUT / "VocalMorph_colab.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in FILES:
        z.write(ROOT / f, f)
    for f in (ROOT / "clipping" / "fonts").iterdir():      # subtitle fonts (Colab has none)
        z.write(f, f.relative_to(ROOT).as_posix())
    for f in dist.rglob("*"):
        if f.is_file():
            z.write(f, f.relative_to(ROOT).as_posix())
    names = z.namelist()
shutil.copy(ROOT / "colab" / "VocalMorph_Colab.ipynb", OUT / "VocalMorph_Colab.ipynb")
# The Kaggle notebook (same steps, Kaggle's paths and secrets), made from make_kaggle_nb.py.
import subprocess, sys
subprocess.run([sys.executable, str(ROOT / "colab" / "make_kaggle_nb.py")], check=True)
shutil.copy(ROOT / "colab" / "VocalMorph_Kaggle.ipynb", OUT / "VocalMorph_Kaggle.ipynb")
assert not any(".env" in n for n in names)
print("\n".join(names))
print(f"\nReady to upload: {OUT}")
