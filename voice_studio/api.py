"""Voice Studio: save a person's voice once, then have it say any text you type (OmniVoice).

Separate from video dubbing (its own server, port 8002, its own folders); it only borrows
settings from dubbing/dub.py.

  GET    /voice/health
  GET    /voice/voices                    saved voices
  POST   /voice/voices                    upload a sample (file, name, language, clean) -> job
  PATCH  /voice/voices/{id}               rename, or correct the sample's transcript -> job
  DELETE /voice/voices/{id}
  GET    /voice/voices/{id}/sample        the trimmed sample the voice is copied from
  POST   /voice/speak                     {voice_id, text, language, speed, takes} -> job
  GET    /voice/jobs/{id}                 progress / result of a job
  GET    /voice/files/{gen}/{name}        generated audio (wav, mp3, WhatsApp ogg)

Run: venv\\Scripts\\python.exe -X utf8 -m uvicorn voice_studio.api:app --host 127.0.0.1 --port 8002
"""
import gc
import os
import json
import logging
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dubbing import dub  # noqa: E402  (settings and model names only)

log = logging.getLogger("voice_studio")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

# VOICE_STUDIO_DIR: where voices and outputs are kept (Colab: in Google Drive).
HOME = Path(os.environ.get("VOICE_STUDIO_DIR") or dub.ROOT / "voice_studio")
VOICES = HOME / "voices"
OUTPUTS = HOME / "outputs"
SR = 24000                     # OmniVoice's sample rate
SAMPLE_MAX = 15.0              # seconds of the sample used to copy the voice (authors: 3-10 s is best)
SAMPLE_MIN = 3.0
IDLE_UNLOAD = 300              # free the voice model's memory after this many idle seconds
MAX_UPLOAD_MB = 100
MAX_TEXT = 3000
LANGS = {"en": "English", "ur": "Urdu"}

app = FastAPI(title="Voice Studio")
jobs, jobs_lock, work = {}, threading.Lock(), queue.Queue()
model_state = {"model": None, "last_used": 0.0}


# ---------------------------------------------------------------- helpers

def ffmpeg(*args):
    p = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("Could not read that audio file. " + p.stderr.strip()[-200:])


def voice_dir(voice_id):
    if not re.fullmatch(r"v_[0-9a-f]{8}", voice_id) or not (VOICES / voice_id / "meta.json").exists():
        raise HTTPException(404, "Unknown voice")
    return VOICES / voice_id


def read_meta(d):
    return json.loads((d / "meta.json").read_text(encoding="utf-8"))


def write_meta(d, meta):
    tmp = d / "meta.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(d / "meta.json")


def set_job(job_id, **changes):
    with jobs_lock:
        jobs.setdefault(job_id, {"id": job_id}).update(changes, updated=time.time())


def new_job(kind, fn, *args):
    job_id = f"j_{uuid.uuid4().hex[:8]}"
    set_job(job_id, kind=kind, state="queued", step="Waiting in line…", error=None, result=None)
    work.put((job_id, fn, args))
    return {"job": job_id}


# ---------------------------------------------------------------- models

def voice_model():
    """OmniVoice, loaded on first use and kept until idle (RAM is tight)."""
    if model_state["model"] is None:
        import torch
        from omnivoice import OmniVoice

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        log.info("Loading OmniVoice on %s...", device)
        model_state["model"] = OmniVoice.from_pretrained(
            dub.OMNIVOICE_MODEL, device_map=device,
            dtype=torch.float16 if device != "cpu" else torch.float32)
    model_state["last_used"] = time.time()
    return model_state["model"]


def unload_if_idle():
    if model_state["model"] is not None and time.time() - model_state["last_used"] > IDLE_UNLOAD:
        model_state["model"] = None
        gc.collect()
        log.info("Voice model unloaded after %d s idle", IDLE_UNLOAD)


def transcribe(path, language):
    """What is said in the sample (OmniVoice copies a voice best when it knows this).
    faster-whisper with the models dubbing already downloaded; freed afterwards."""
    from faster_whisper import WhisperModel

    def run(model_name, lang):
        model = WhisperModel(model_name, device=dub.WHISPER_DEVICE, compute_type=dub.WHISPER_COMPUTE)
        try:
            # The audio, not the file: faster-whisper's file reading (PyAV) breaks with newer PyAV.
            segments, info = model.transcribe(dub.load_mono(path, 16000), language=lang, beam_size=5,
                                              vad_filter=True)
            return " ".join(s.text.strip() for s in segments).strip(), info.language
        finally:
            del model
            gc.collect()

    if language == "auto":
        text, language = run(dub.WHISPER_MODEL, None)
        if language not in ("ur", "hi"):
            return text, language
        language = "ur"
    if language == "ur":
        text, _ = run(dub.WHISPER_MODELS["ur"], "ur")
        return text, "ur"
    text, _ = run(dub.WHISPER_MODEL, language)
    return text, language


def pick_sample(audio):
    """Up to SAMPLE_MAX seconds of speech: silence trimmed, cut at a quiet moment."""
    import librosa

    audio, _ = librosa.effects.trim(audio, top_db=35)
    if len(audio) / SR < SAMPLE_MIN:
        raise RuntimeError(f"The sample has under {SAMPLE_MIN:.0f} seconds of speech. "
                           "Use 10–30 seconds of the person talking.")
    if len(audio) / SR > SAMPLE_MAX:
        hop = int(0.02 * SR)
        lo, hi = int(8 * SR), int(SAMPLE_MAX * SR)
        window = audio[lo:hi]
        frames = window[: len(window) // hop * hop].reshape(-1, hop)
        cut = lo + int(np.argmin(np.sqrt((frames ** 2).mean(axis=1)))) * hop + hop // 2
        audio = audio[:cut]
        fade = int(0.03 * SR)
        audio[-fade:] *= np.linspace(1, 0, fade)
    return audio.astype(np.float32)


def build_prompt(d, ref_text):
    from omnivoice.models.omnivoice import VoiceClonePrompt  # noqa: F401  (load/save format)

    model = voice_model()
    prompt = model.create_voice_clone_prompt(ref_audio=str(d / "sample.wav"), ref_text=ref_text)
    prompt.save(str(d / "prompt.pt"))
    return prompt.ref_text


# ---------------------------------------------------------------- jobs

def job_add_voice(job_id, d, raw, language, clean):
    meta = read_meta(d)
    wav = d / "upload.wav"
    set_job(job_id, step="Reading the audio…")
    ffmpeg("-i", raw, "-vn", "-ac", "1", "-ar", SR, wav)
    if clean:
        set_job(job_id, step="Removing background music and noise (about 1 minute)…")
        sep = d / "separated"
        p = subprocess.run([sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs",
                            "-o", str(sep), str(wav)], capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError("Background removal failed. Try again without it.")
        ffmpeg("-i", sep / "htdemucs" / "upload" / "vocals.wav", "-ac", "1", "-ar", SR, wav)
        shutil.rmtree(sep, ignore_errors=True)
    audio, _ = sf.read(wav, dtype="float32")
    sample = pick_sample(audio if audio.ndim == 1 else audio.mean(axis=1))
    sf.write(d / "sample.wav", sample, SR)
    wav.unlink(missing_ok=True)

    set_job(job_id, step="Writing down what is said in the sample…")
    text, language = transcribe(d / "sample.wav", language)
    if not text:
        raise RuntimeError("No speech was found in the sample.")
    set_job(job_id, step="Learning the voice (the first time loads the model, about 1 minute)…")
    meta.update(ref_text=build_prompt(d, text), sample_language=language,
                sample_seconds=round(len(sample) / SR, 1), ready=True)
    write_meta(d, meta)
    return meta


def job_retext(job_id, d, ref_text):
    set_job(job_id, step="Learning the voice again with the corrected words…")
    meta = read_meta(d)
    meta.update(ref_text=build_prompt(d, ref_text), ready=True)
    write_meta(d, meta)
    return meta


def job_speak(job_id, d, text, language, speed, takes):
    from omnivoice.models.omnivoice import VoiceClonePrompt

    meta = read_meta(d)
    set_job(job_id, step="Loading the voice model (the first time takes about 1 minute)…")
    model = voice_model()
    prompt = VoiceClonePrompt.load(str(d / "prompt.pt"))
    gen = f"g_{uuid.uuid4().hex[:8]}"
    out = OUTPUTS / gen
    out.mkdir(parents=True)
    (out / "request.json").write_text(json.dumps(
        {"voice": meta["id"], "voice_name": meta["name"], "text": text, "language": language,
         "speed": speed, "created": time.time()}, ensure_ascii=False, indent=2), encoding="utf-8")
    results = []
    for k in range(1, takes + 1):
        set_job(job_id, step=f"Speaking take {k} of {takes}…")
        t0 = time.time()
        wav = model.generate(text=text, language=language, voice_clone_prompt=prompt,
                             speed=speed if abs(speed - 1.0) > 0.01 else None,
                             num_step=dub.OMNIVOICE_STEPS)[0]
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        peak = float(np.abs(wav).max()) if len(wav) else 0.0
        if peak > 0.98:
            wav *= 0.98 / peak
        model_state["last_used"] = time.time()
        name = f"take_{k}"
        sf.write(out / f"{name}.wav", wav, SR)
        ffmpeg("-i", out / f"{name}.wav", "-b:a", "192k", out / f"{name}.mp3")
        ffmpeg("-i", out / f"{name}.wav", "-ac", "1", "-ar", 48000, "-c:a", "libopus", "-b:a", "48k",
               "-application", "voip", out / f"{name}.ogg")
        base = f"/voice/files/{gen}"
        results.append({"take": k, "seconds": round(len(wav) / SR, 1),
                        "wav": f"{base}/{name}.wav", "mp3": f"{base}/{name}.mp3", "ogg": f"{base}/{name}.ogg"})
        log.info("Take %d: %.1f s of speech in %.0f s", k, len(wav) / SR, time.time() - t0)
        set_job(job_id, result={"generation": gen, "takes": results})
    return {"generation": gen, "takes": results}


def worker():
    while True:
        try:
            job_id, fn, args = work.get(timeout=30)
        except queue.Empty:
            unload_if_idle()
            continue
        set_job(job_id, state="running")
        try:
            set_job(job_id, state="done", step=None, result=fn(job_id, *args))
        except Exception as e:  # noqa: BLE001  (shown to the user)
            log.exception("Job %s failed", job_id)
            set_job(job_id, state="error", step=None, error=str(e) or e.__class__.__name__)
            if fn is job_add_voice:
                d = args[0]
                meta = read_meta(d) if (d / "meta.json").exists() else {}
                if not meta.get("ready"):
                    shutil.rmtree(d, ignore_errors=True)


@app.on_event("startup")
def start_worker():
    VOICES.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=worker, daemon=True).start()


# ---------------------------------------------------------------- endpoints

@app.get("/voice/health")
def health():
    return {"ok": True, "model_loaded": model_state["model"] is not None, "queued": work.qsize()}


@app.get("/voice/voices")
def list_voices():
    voices = [read_meta(p.parent) for p in VOICES.glob("v_*/meta.json")]
    return sorted((v for v in voices if v.get("ready")), key=lambda v: -v["created"])


@app.post("/voice/voices")
async def add_voice(file: UploadFile = File(...), name: str = Form(""), language: str = Form("ur"),
                    clean: bool = Form(False)):
    if language not in ("ur", "en", "auto"):
        raise HTTPException(400, "Language must be ur, en or auto.")
    voice_id = f"v_{uuid.uuid4().hex[:8]}"
    d = VOICES / voice_id
    d.mkdir(parents=True)
    ext = Path(file.filename or "").suffix.lower()
    raw = d / f"original{ext if ext[1:].isalnum() and len(ext) <= 6 else '.bin'}"
    size = 0
    with open(raw, "wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * (1 << 20):
                f.close()
                shutil.rmtree(d, ignore_errors=True)
                raise HTTPException(413, f"The file is larger than {MAX_UPLOAD_MB} MB.")
            f.write(chunk)
    name = name.strip()[:60] or Path(file.filename or "Voice").stem[:60]
    write_meta(d, {"id": voice_id, "name": name, "created": time.time(), "ready": False,
                   "filename": file.filename})
    return new_job("add_voice", job_add_voice, d, raw, language, clean)


@app.patch("/voice/voices/{voice_id}")
def edit_voice(voice_id: str, payload: dict = Body(...)):
    d = voice_dir(voice_id)
    meta = read_meta(d)
    if "name" in payload and str(payload["name"]).strip():
        meta["name"] = str(payload["name"]).strip()[:60]
        write_meta(d, meta)
    ref_text = str(payload.get("ref_text") or "").strip()
    if ref_text and ref_text != meta.get("ref_text"):
        return new_job("retext", job_retext, d, ref_text)
    return {"voice": meta}


@app.delete("/voice/voices/{voice_id}")
def delete_voice(voice_id: str):
    shutil.rmtree(voice_dir(voice_id), ignore_errors=True)
    return {"deleted": voice_id}


@app.get("/voice/voices/{voice_id}/sample")
def voice_sample(voice_id: str):
    return FileResponse(voice_dir(voice_id) / "sample.wav", media_type="audio/wav")


@app.post("/voice/speak")
def speak(payload: dict = Body(...)):
    d = voice_dir(str(payload.get("voice_id", "")))
    if not read_meta(d).get("ready"):
        raise HTTPException(400, "That voice is still being prepared.")
    text = re.sub(r"\s+", " ", str(payload.get("text", ""))).strip()
    if not text:
        raise HTTPException(400, "Type something for the voice to say.")
    if len(text) > MAX_TEXT:
        raise HTTPException(400, f"Text is too long ({len(text)} characters; the limit is {MAX_TEXT}).")
    language = payload.get("language", "en")
    if language not in LANGS:
        raise HTTPException(400, "Language must be en or ur.")
    if language == "ur" and not re.search(r"[؀-ۿ]", text):
        raise HTTPException(400, "For Urdu, write the text in Urdu script (اردو), not Roman Urdu.")
    speed = min(1.3, max(0.7, float(payload.get("speed", 1.0))))
    takes = min(3, max(1, int(payload.get("takes", 1))))
    return new_job("speak", job_speak, d, text, language, speed, takes)


@app.get("/voice/jobs/{job_id}")
def get_job(job_id: str):
    with jobs_lock:
        if job_id not in jobs:
            raise HTTPException(404, "Unknown job (the server may have restarted).")
        job = dict(jobs[job_id])
    job["queue_position"] = work.qsize() if job["state"] == "queued" else 0
    return job


@app.get("/voice/files/{gen}/{name}")
def get_file(gen: str, name: str):
    if not re.fullmatch(r"g_[0-9a-f]{8}", gen) or not re.fullmatch(r"take_\d\.(wav|mp3|ogg)", name):
        raise HTTPException(404, "Not found")
    path = OUTPUTS / gen / name
    if not path.exists():
        raise HTTPException(404, "Not found")
    types = {"wav": "audio/wav", "mp3": "audio/mpeg", "ogg": "audio/ogg"}
    return FileResponse(path, media_type=types[name.rsplit(".", 1)[1]], filename=name)
