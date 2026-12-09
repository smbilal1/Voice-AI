"""HTTP API for the dubbing pipeline (dub.py), used by the frontend's Video Dubbing tab.

Each upload becomes a job folder under dubbing/work/. Stages run one job at a time
as dub.py subprocesses, so each model's memory is released when its stage ends.

  POST /dub/jobs                     upload a video (+ optional Urdu/Hindi .srt/.vtt) -> mp3 + subtitles
  GET  /dub/jobs/{id}                status, lines, file links
  POST /dub/jobs/{id}/generate       (optionally edited) subtitles -> dubbed video + mp3
  POST /dub/jobs/{id}/split          split a line in two (e.g. two people talking)
  GET  /dub/jobs/{id}/files/{name}   download an output file
  GET  /dub/jobs/{id}/subtitles.vtt  subtitles for the browser's video player

Run from the project root:
  venv\\Scripts\\python.exe -X utf8 -m uvicorn dubbing.api:app --host 127.0.0.1 --port 8001
"""

import argparse
import importlib.util
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from typing import Any

import soundfile as sf
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse

from dubbing import dub

log = logging.getLogger("dub.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

DUB_SCRIPT = dub.ROOT / "dubbing" / "dub.py"
# No length limit unless DUB_MAX_SECONDS is set (a long video takes long: ~30 s per line on the CPU).
MAX_SECONDS = float(os.environ.get("DUB_MAX_SECONDS") or "inf")
MAX_UPLOAD_MB = float(os.environ.get("DUB_MAX_UPLOAD_MB", 500))
# Dubbing directions: (language spoken in the video, language of the dub and subtitles).
DIRECTIONS = {"en-ur": ("en", "ur"), "ur-en": ("ur", "en")}
# OmniVoice reads the Urdu subtitle directly; XTTS needs it converted to Devanagari first.
VOICE_MODELS = ["omnivoice", "xtts"] if importlib.util.find_spec("omnivoice") else ["xtts"]
JOB_ID = re.compile(r"^job_[0-9a-f]{8}$")

app = FastAPI(title="VocalMorph Dubbing API")
jobs = queue.Queue()
state_lock = threading.Lock()


# ---------------------------------------------------------------- job state

def job_dir(job_id):
    if not JOB_ID.match(job_id):
        raise HTTPException(404, "Unknown job")
    d = dub.WORK_DIR / job_id
    if not (d / "status.json").exists():
        raise HTTPException(404, "Unknown job")
    return d


def load_status(d):
    return json.loads((d / "status.json").read_text(encoding="utf-8"))


def save_status(d, **changes):
    with state_lock:
        path = d / "status.json"
        status = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        status.update(changes, updated=time.time())
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        return status


def job_langs(status):
    """(source, target) language of a job. Jobs from before directions existed are en -> ur."""
    return status.get("source", "en"), status.get("target", "ur")


def outputs(d):
    """Files the frontend may link to, keyed by role."""
    name = d.name
    _, target = job_langs(load_status(d))
    candidates = {
        "video": "clip.mp4",
        "original_mp3": "original.mp3",
        "subtitles_srt": f"{name}_{target}.srt",
        "dubbed_video": f"{name}_{target}.mp4",
        "dubbed_mp3": f"{name}_{target}.mp3",
        "dubbed_ogg": f"{name}_{target}.ogg",
    }
    return {role: f"/dub/jobs/{name}/files/{f}" for role, f in candidates.items() if (d / f).exists()}


# ---------------------------------------------------------------- worker

AIS = ("gemini", "openai")


def job_ai(status):
    """The AI that writes this job's dub lines: "openai" (ChatGPT) or "gemini". Jobs translated
    otherwise (Google, your own subtitles) use the default: ChatGPT when its key is there."""
    return status.get("engine") if status.get("engine") in AIS else dub.AI_PROVIDER


def engine_for(ai, subs_name=None, target="ur"):
    """The translate engine for a new job: the chosen AI if its key is there, else the other AI,
    else Google Translate. Your own Urdu subtitles are converted offline."""
    if subs_name and target == "ur":
        return "local"
    have = {"openai": bool(os.environ.get("OPENAI_API_KEY")), "gemini": bool(os.environ.get("GEMINI_API_KEY"))}
    for name in ([ai] if ai in AIS else []) + ["openai", "gemini"]:
        if have[name]:
            return name
    return "google"


def apply_streamer(d, on=True, label=None):
    """Streamer only: lines of other voices (game, cutscenes, teammates) are left out of the dub
    (the original plays). Only lines this step removed are put back when it is switched off or the
    streamer changes; lines you removed or put back yourself stay as you set them."""
    with state_lock:
        status = load_status(d)
    info = dict(status.get("streamer") or {})
    turns = dub.read_json(d / "voices.json", {}).get("turns", [])
    manual = {int(k): v for k, v in (info.get("manual") or {}).items()}
    rows = dub.read_lines(d)
    for r in rows:                                   # undo this step's own earlier removals
        i = int(r["id"])
        if i in (info.get("auto_kept") or []) and i not in manual:
            r["keep"] = ""
    info.update(on=on, auto_kept=[], classes={})
    if on:
        if not turns:
            info["error"] = ("Speaker detection has not run for this video (it needs HF_TOKEN), so the "
                             "streamer cannot be told apart.")
        else:
            info.pop("error", None)
            speakers = dub.speakers_summary(rows, turns)
            info["speakers"] = speakers
            label = label or info.get("label")
            if label not in {x["label"] for x in speakers}:
                label = speakers[0]["label"] if speakers else None
            info["label"] = label
            classes = dub.classify_voices(rows, turns, label) if label else {}
            info["classes"] = {str(k): v for k, v in classes.items()}
            for r in rows:
                i = int(r["id"])
                if classes.get(i) == "other" and i not in manual and not r["keep"]:
                    r["keep"] = "1"
                    info["auto_kept"].append(i)
    dub.write_lines(d, rows)
    save_status(d, streamer=info)
    log.info("Streamer only %s: streamer %s, %d line(s) left with their original voice",
             "on" if on else "off", info.get("label"), len(info["auto_kept"]))
    return info


def run_stage(d, stage, *args):
    save_status(d, stage=stage)
    cmd = [sys.executable, "-X", "utf8", str(DUB_SCRIPT), stage, "--name", d.name, *map(str, args)]
    with open(d / "job.log", "a", encoding="utf-8") as logf:
        logf.write(f"\n=== {stage} ===\n")
        logf.flush()
        proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=dub.ROOT,
                              env={**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1", "DUB_AI": job_ai(load_status(d))})
    if proc.returncode != 0:
        # dub.py exits with a readable message for expected problems; show that if there is one.
        tail = (d / "job.log").read_text(encoding="utf-8", errors="replace").rsplit(f"=== {stage} ===", 1)[-1]
        last = next((l.strip() for l in reversed(tail.splitlines()) if l.strip()), "")
        if last and "Error" not in last and not last.startswith(("File ", "raise ", "^")):
            raise RuntimeError(last)
        raise RuntimeError(f"{stage} failed (exit code {proc.returncode}); see job.log for details")


def process_upload(d):
    status = load_status(d)
    source, target = job_langs(status)
    run_stage(d, "prepare", d / status.get("input_file", "input.mp4"))
    # Who speaks when: hints where two people talk, and tightens the timing of uploaded
    # subtitles. Skips itself without HF_TOKEN.
    run_stage(d, "diarize")
    if status.get("subtitle_file"):
        # Your own subtitles instead of transcription. English video: the Urdu to say
        # (Urdu -> Devanagari is done offline). Urdu video: a transcript to translate.
        run_stage(d, "import-subs", "--file", d / status["subtitle_file"], "--source", source)
    else:
        run_stage(d, "transcribe", "--force", "--language", source)
    run_stage(d, "translate", "--source", source, "--subtitles", target, "--engine", status.get("engine", "google"))
    if (load_status(d).get("streamer") or {}).get("on"):
        apply_streamer(d)                        # game and other voices keep their original sound
    dub.write_srt(d, dub.read_lines(d), f"{d.name}_{target}.srt")
    save_status(d, state="ready", stage=None)


def spoken_language(voice_model, target):
    """XTTS has no Urdu: it speaks Urdu lines as Hindi (Devanagari)."""
    return "hi" if voice_model == "xtts" and target == "ur" else target


def process_generate(d, only, voice_model, word_effects=False, mix=True, accent="actor", turns=True):
    """Synthesize the lines in `only` (None = all), then check them and build the final
    video. mix=False ("Dub this line"): stop after checking, so one line can be tried fast."""
    status = load_status(d)
    source, target = job_langs(status)
    # Old failed takes of lines being redone, so they are not counted as failed again.
    for f in (d / "rejected").glob("line_*.wav"):
        if only is None or int(f.stem.split("_")[1]) in only:
            f.unlink()
    if source == "ur":
        # Lines Gemini could not listen to at upload: sung ones keep the original (the song).
        run_stage(d, "songs")
    spoken = spoken_language(voice_model, target)
    if spoken == "hi":
        # Fills target_text (Devanagari) for edited lines, which the generate endpoint cleared.
        run_stage(d, "translate", "--source", source, "--subtitles", target, "--engine", status.get("engine", "google"))
    # OmniVoice speaks to the exact length on the first take; XTTS gets two tries at a good length.
    takes = "1" if voice_model == "omnivoice" else "2"
    if only != []:                     # [] = nothing left to synthesize
        synth_args = ["--engine", voice_model, "--language", spoken, "--takes", takes, "--accent", accent]
        synth_args += ["--turns"] if turns else []
        synth_args += ["--only", ",".join(map(str, only))] if only else []
        run_stage(d, "synth", *synth_args, *(["--word-effects"] if word_effects else []))
        if word_effects:
            # Draw out ~words~ and stress *words* like the actor did.
            run_stage(d, "effects", *(["--only", ",".join(map(str, only))] if only else []))
    if only != []:
        # Lines not redone keep their earlier scores.
        run_stage(d, "check", "--language", spoken, "--source-language", source,
                  *(["--only", ",".join(map(str, only))] if only else []))
    if not mix:
        save_status(d, state="done" if status.get("generated") else "ready", stage=None, line_run=None,
                    needs_mix=True,
                    # So the next Generate does not see a "changed" effects setting and redo these lines.
                    word_effects_used=status.get("word_effects_used", word_effects),
                    turns_used=status.get("turns_used", turns),
                    voice_model_used=status.get("voice_model_used") or voice_model,
                    accent_used=used_accent(status) or accent)
        return
    run_stage(d, "mix", "--language", target, "--source-language", source)
    save_status(d, state="done", stage=None, generated=True, voice_model_used=voice_model,
                word_effects_used=word_effects, needs_mix=False, line_run=None, accent_used=accent,
                turns_used=turns, turns_version=dub.TURNS_VERSION)


ACCENTS = dub.ACCENTS


def used_accent(status):
    """The accent the job's lines were made with; jobs from before the option: the actor's."""
    used = status.get("accent_used") or ("actor" if status.get("voice_model_used") else None)
    return "clear" if used == "english" else used


def worker():
    while True:
        d, task, arg = jobs.get()
        try:
            if task == "upload":
                process_upload(d)
            elif callable(task):                 # Clipping (clipping/api.py) queues its own steps
                task(d, *arg)
            else:
                process_generate(d, *arg)
        except Exception as e:
            log.exception("job %s failed", d.name)
            save_status(d, state="error", error=str(e))
        finally:
            jobs.task_done()


@app.on_event("startup")
def startup():
    # Jobs that were running when the server stopped cannot resume mid-stage.
    if dub.WORK_DIR.exists():
        for status_file in dub.WORK_DIR.glob("job_*/status.json"):
            status = json.loads(status_file.read_text(encoding="utf-8"))
            if status.get("state") in ("queued", "processing", "generating"):
                # With lines.csv the job can go on: Generate redoes only the lines still missing.
                resumable = (status_file.parent / "lines.csv").exists()
                save_status(status_file.parent, state="error",
                            error="Interrupted by a restart. Click Generate to continue: finished lines are kept."
                            if resumable else "Interrupted by a server restart. Upload again.")
    threading.Thread(target=worker, daemon=True).start()


# ---------------------------------------------------------------- endpoints

def check_subtitles(raw):
    """Reject a bad subtitle file at upload time instead of minutes later."""
    for encoding in ("utf-8-sig", "utf-16", "cp1256"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise HTTPException(400, "Could not read the subtitle file. Save it as UTF-8 and try again.")
    cues = dub.parse_subtitles(text)
    if not cues:
        raise HTTPException(400, "No subtitles found. Upload an .srt or .vtt file with timings.")
    joined = " ".join(c[2] for c in cues)
    if not (dub.is_urdu_script(joined) or dub.is_devanagari(joined)):
        raise HTTPException(400, "This subtitle file is written in English letters (Roman Urdu or English). "
                                 "Upload subtitles in Urdu (اردو) or Hindi (हिन्दी) script — for an ElevenLabs "
                                 "transcript, the original Hindi-script file, not a Roman Urdu copy.")
    return len(cues)


@app.post("/dub/jobs")
async def create_job(video: UploadFile | None = File(None), subtitles: UploadFile | None = File(None),
                     direction: str = Form("en-ur"), link: str = Form(""), ai: str = Form("openai"),
                     streamer_only: bool = Form(False)):
    """A video file, or a link (YouTube...) that is downloaded first."""
    if direction not in DIRECTIONS:
        raise HTTPException(400, f"Unknown direction {direction!r}; use one of: {', '.join(DIRECTIONS)}")
    link = link.strip()
    if (video is None or not video.filename) and not link:
        raise HTTPException(400, "Choose a video file or paste a video link.")
    if link and not LINK.match(link):
        raise HTTPException(400, "That does not look like a link (it should start with https://).")
    source, target = DIRECTIONS[direction]
    subs_raw, subs_name = None, None
    if subtitles is not None and subtitles.filename:
        ext = os.path.splitext(subtitles.filename)[1].lower()
        if ext not in (".srt", ".vtt"):
            raise HTTPException(400, "Subtitles must be an .srt or .vtt file.")
        subs_raw = await subtitles.read()
        check_subtitles(subs_raw)
        subs_name = f"uploaded_subtitles{ext}"

    job_id = f"job_{uuid.uuid4().hex[:8]}"
    d = dub.WORK_DIR / job_id
    d.mkdir(parents=True)
    if subs_raw is not None:
        (d / subs_name).write_bytes(subs_raw)
    if streamer_only:
        save_status(d, streamer={"on": True})      # applied once the lines are written
    if link and (video is None or not video.filename):
        source, target = DIRECTIONS[direction]
        save_status(d, id=job_id, filename=link, link=link, duration=None, input_file=None,
                    engine=engine_for(ai, subs_name, target),
                    state="processing", stage="download", error=None, created=time.time(),
                    direction=direction, source=source, target=target, audio_only=False,
                    subtitle_file=subs_name, subtitle_name=subtitles.filename if subs_name else None)
        threading.Thread(target=fetch_link_job, daemon=True,
                         args=(d, link, direction, subs_name, subtitles.filename if subs_name else None, ai)).start()
        return get_job(job_id)
    # Keep the extension so ffmpeg reads audio-only files (.ogg voice notes, .mp3) correctly.
    ext = os.path.splitext(video.filename or "")[1].lower()
    if not ext or not ext[1:].isalnum() or len(ext) > 6:
        ext = ".mp4"
    dest = d / f"input{ext}"
    size = 0
    with open(dest, "wb") as f:
        while chunk := await video.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * (1 << 20):
                f.close()
                shutil.rmtree(d, ignore_errors=True)
                raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB:.0f} MB.")
            f.write(chunk)

    try:
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "csv=p=0", str(dest)], capture_output=True, text=True, check=True)
        duration = float(probe.stdout.strip())
    except (subprocess.CalledProcessError, ValueError):
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, "That file is not a readable video or audio file.")
    if duration > MAX_SECONDS:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, f"The file is {duration:.0f} s long; the limit is {MAX_SECONDS:.0f} s. Trim it first.")

    start_job(d, dest, video.filename, duration, direction, subs_name,
              subtitles.filename if subs_name else None, ai)
    return get_job(job_id)


def start_job(d, dest, filename, duration, direction, subs_name=None, subs_display=None, ai="openai"):
    """Save a new job's status and queue its upload stages."""
    source, target = DIRECTIONS[direction]
    save_status(d, id=d.name, filename=filename, duration=round(duration, 1),
                input_file=dest.name, audio_only=not dub.has_video(dest),
                state="processing", stage="queued", error=None, created=time.time(),
                subtitle_file=subs_name, subtitle_name=subs_display,
                direction=direction, source=source, target=target,
                # ChatGPT or Gemini writes the whole script sized to each actor's timing; Google
                # Translate for lines they could not do.
                engine=engine_for(ai, subs_name, target))
    jobs.put((d, "upload", None))


# ---------------------------------------------------------------- video links (yt-dlp)

LINK = re.compile(r"^https?://[^\s]+$")


def download_link(url, d, max_seconds):
    """Download the video at `url` (YouTube and the other sites yt-dlp knows) into d/input.mp4,
    up to 1080p. Returns (path, title). Raises RuntimeError with a message for the page."""
    cmd = [sys.executable, "-m", "yt_dlp", "--no-playlist", "--no-progress", "--no-simulate", "--newline",
           "--match-filters", f"duration<=?{int(max_seconds)} & !is_live" if max_seconds != float("inf") else "!is_live",
           "-f", "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080][ext=mp4]/bv*[height<=1080]+ba/b",
           "--merge-output-format", "mp4", "-o", str(d / "input.%(ext)s"),
           "--print", "before_dl:TITLE=%(title)s", "--print", "after_move:FILE=%(filepath)s", url]
    if shutil.which("node"):
        cmd[3:3] = ["--js-runtimes", "node"]          # YouTube's player checks need a JavaScript runtime
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800)
    except subprocess.TimeoutExpired:
        raise RuntimeError("The download took longer than 30 minutes and was stopped.")
    out = p.stdout + "\n" + p.stderr
    with open(d / "job.log", "a", encoding="utf-8") as logf:
        logf.write(f"\n=== download ===\n{url}\n{out[-6000:]}\n")
    title = next((l[6:].strip() for l in p.stdout.splitlines() if l.startswith("TITLE=")), "")
    path = next((Path(l[5:].strip()) for l in p.stdout.splitlines() if l.startswith("FILE=")), None)
    if p.returncode == 0 and path and path.exists():
        return path, title or "video"
    low = out.lower()
    # A video the filter skips (too long, live) ends "successfully" with no file; --print hides why.
    if "does not pass filter" in low or (p.returncode == 0 and not path):
        raise RuntimeError(f"That video is longer than {max_seconds / 60:.0f} minutes (the limit here), "
                           "or it is a live stream.")
    if "confirm you" in low or "not a bot" in low or "sign in to" in low:
        raise RuntimeError("YouTube refused the download from this computer (it often blocks cloud servers "
                           "like Colab). Download the video yourself and upload the file instead.")
    if "unsupported url" in low:
        raise RuntimeError("That link is not a video page the downloader can read.")
    error = next((l.split("ERROR:", 1)[1].strip() for l in reversed(out.splitlines()) if "ERROR:" in l), "")
    raise RuntimeError(f"Could not download that video: {error or 'unknown error (see job.log)'}")


def parse_time(text):
    """Seconds from "1:05:00", "65:00", "3900" or "1h5m30s". None for an empty text."""
    text = (text or "").strip().lower().replace(" ", "")
    if not text:
        return None
    m = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?", text)
    if m and any(m.groups()):
        h, mi, s = (float(x or 0) for x in m.groups())
        return h * 3600 + mi * 60 + s
    try:
        parts = [float(x) for x in text.split(":")]
    except ValueError:
        raise ValueError(f"Cannot read the time {text!r}: write it like 1:05:00")
    if len(parts) > 3:
        raise ValueError(f"Cannot read the time {text!r}: write it like 1:05:00")
    total = 0.0
    for x in parts:
        total = total * 60 + x
    return total


def yt_dlp_cmd():
    cmd = [sys.executable, "-m", "yt_dlp", "--no-playlist", "--no-progress", "--newline"]
    if shutil.which("node"):
        cmd += ["--js-runtimes", "node"]              # YouTube's player checks need a JavaScript runtime
    return cmd


def link_info(url):
    """(title, is_live, duration) of a video link, without downloading it."""
    p = subprocess.run(yt_dlp_cmd() + ["--skip-download", "--print", "%(title)s\t%(is_live)s\t%(duration)s", url],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    line = next((l for l in reversed(p.stdout.splitlines()) if "\t" in l), "")
    if not line:
        error = next((l.split("ERROR:", 1)[1].strip() for l in reversed(p.stderr.splitlines()) if "ERROR:" in l), "")
        raise RuntimeError(f"Could not read that link: {error or 'no video found'}")
    title, live, duration = (line.split("\t") + ["", ""])[:3]
    try:
        duration = float(duration)
    except ValueError:
        duration = None
    return title or "video", live == "True", duration


def record_live(url, d, minutes, progress=None):
    """Record the next `minutes` of a live stream into d/input.mp4 (up to 1080p). Returns
    (path, title). (Going back in a live stream is not possible: YouTube's live format cannot be
    cut, so it is recorded from now.)"""
    title, live, _ = link_info(url)
    if not live:
        raise RuntimeError("That video is not live now. For a finished stream, use From / To instead.")
    p = subprocess.run(yt_dlp_cmd() + ["-g", "-f", "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b", url],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    urls = [l.strip() for l in p.stdout.splitlines() if l.strip().startswith("http")]
    if not urls:
        raise RuntimeError("Could not open the live stream. Try again in a minute.")
    dest = d / "input.mp4"
    inputs = sum((["-i", u] for u in urls[:2]), [])
    maps = ["-map", "0:v:0", "-map", "1:a:0"] if len(urls) >= 2 else ["-map", "0:v:0", "-map", "0:a:0?"]
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-t", str(int(minutes * 60)), *maps,
                             "-c", "copy", "-movflags", "+faststart", str(dest)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    start = time.time()
    while proc.poll() is None:
        if progress:
            progress(min(1.0, (time.time() - start) / (minutes * 60)))
        time.sleep(5)
    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size < 100_000:
        raise RuntimeError("Recording the live stream failed: " + (proc.stderr.read() or "")[-300:])
    return dest, f"{title} (live, {minutes} min)"


def download_range(url, d, start, end, max_seconds, progress=None):
    """Only the part [start, end] (seconds) of a long video or finished stream, into d/input.mp4:
    the video is downloaded at up to 720p (cutting while downloading is too slow on YouTube),
    then the part is cut out and the rest deleted. Returns (path, title)."""
    title, live, duration = link_info(url)
    if live:
        raise RuntimeError("That stream is still live: use the Record buttons, or wait until it ends.")
    if duration and start >= duration:
        raise RuntimeError(f"The video is only {duration / 60:.0f} minutes long.")
    if duration:
        end = min(end, duration)
    if end - start > max_seconds:
        raise RuntimeError(f"That part is {(end - start) / 60:.0f} minutes; the limit is {max_seconds / 60:.0f}.")
    full_dir = d / "download"
    full_dir.mkdir(exist_ok=True)
    cmd = yt_dlp_cmd() + ["--no-simulate", "--match-filters", f"duration<=?{int(MAX_SOURCE_SECONDS)} & !is_live",
                          "-f", "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/bv*[height<=720]+ba/b",
                          "--merge-output-format", "mp4", "-o", str(full_dir / "full.%(ext)s"),
                          "--print", "after_move:FILE=%(filepath)s", url]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=6 * 3600)
    path = next((Path(l[5:].strip()) for l in p.stdout.splitlines() if l.startswith("FILE=")), None)
    if p.returncode != 0 or not path or not path.exists():
        if p.returncode == 0:
            raise RuntimeError(f"That video is longer than {MAX_SOURCE_SECONDS / 3600:.0f} hours, or it is live.")
        error = next((l.split("ERROR:", 1)[1].strip() for l in reversed(p.stderr.splitlines()) if "ERROR:" in l), "")
        raise RuntimeError(f"Could not download that video: {error or 'unknown error'}")
    if progress:
        progress(0.95)
    dest = d / "input.mp4"
    run = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", str(path),
                          "-t", f"{end - start:.2f}", "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
                          "-movflags", "+faststart", str(dest)], capture_output=True, text=True)
    shutil.rmtree(full_dir, ignore_errors=True)
    if run.returncode != 0 or not dest.exists():
        raise RuntimeError("Could not cut that part: " + run.stderr[-300:])
    return dest, f"{title} ({fmt_clock(start)}-{fmt_clock(end)})"


MAX_SOURCE_SECONDS = 12 * 3600       # a From/To part may come from a video up to 12 hours long


def fmt_clock(seconds):
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def probe_seconds(path):
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return float(probe.stdout.strip())
    except ValueError:
        raise RuntimeError("The downloaded file is not a readable video.")


def link_filename(title):
    return (re.sub(r'[\\/:*?"<>|]+', " ", title).strip()[:120] or "video") + ".mp4"


def fetch_link_job(d, url, direction, subs_name, subs_display, ai="openai"):
    """In a thread (not the job queue, so a download never waits for a dub): download, then
    queue the job like an upload."""
    try:
        dest, title = download_link(url, d, MAX_SECONDS)
        duration = probe_seconds(dest)
        if duration > MAX_SECONDS:
            raise RuntimeError(f"The video is {duration:.0f} s long; the limit is {MAX_SECONDS:.0f} s.")
        start_job(d, dest, link_filename(title), duration, direction, subs_name, subs_display, ai)
    except Exception as e:                      # noqa: BLE001  (shown on the page)
        log.warning("link %s failed: %s", url, e)
        save_status(d, state="error", stage=None, error=str(e))


def queue_job_from_file(src, filename, direction, ai="openai", voices=None):
    """A dubbing job from a file already on disk (Clipping's "Dub this clip"). Returns its id.
    `voices`: Clipping's Streamer only speaker turns for this clip; the job then has Streamer only
    on, with the same streamer as on the whole video."""
    if direction not in DIRECTIONS:
        raise HTTPException(400, f"Unknown direction {direction!r}")
    job_id = f"job_{uuid.uuid4().hex[:8]}"
    d = dub.WORK_DIR / job_id
    d.mkdir(parents=True)
    dest = d / ("input" + (os.path.splitext(str(src))[1].lower() or ".mp4"))
    shutil.copyfile(src, dest)
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", str(dest)], capture_output=True, text=True)
    try:
        duration = float(probe.stdout.strip())
    except ValueError:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(500, "The cut clip could not be read.")
    if duration > MAX_SECONDS:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, f"The clip is {duration:.0f} s long; dubbing takes up to {MAX_SECONDS:.0f} s.")
    if voices:                                   # before start_job: the worker may begin at once
        dub.write_json(d / "voices.json", voices)
        save_status(d, streamer={"on": True, "label": voices["label"]})
    start_job(d, dest, filename, duration, direction, ai=ai)
    return job_id


@app.get("/dub/jobs")
def list_jobs():
    """Every job, newest first, for the page's "Previous jobs" list (on Colab each run gets a
    new link, and the page only remembers its last job per link)."""
    out = []
    for f in dub.WORK_DIR.glob("job_*/status.json") if dub.WORK_DIR.exists() else []:
        if not JOB_ID.match(f.parent.name):
            continue
        try:
            st = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.append({"id": f.parent.name, "filename": st.get("filename") or f.parent.name,
                    "state": st.get("state"), "generated": bool(st.get("generated")),
                    "created": st.get("created"), "updated": st.get("updated"),
                    "duration": st.get("duration"), "direction": st.get("direction")})
    out.sort(key=lambda j: j["updated"] or j["created"] or 0, reverse=True)
    return out


@app.get("/dub/jobs/{job_id}")
def get_job(job_id: str):
    d = job_dir(job_id)
    status = load_status(d)
    status["queue_position"] = jobs.qsize() if status.get("stage") == "queued" else 0
    status["files"] = outputs(d)
    status["voices_found"] = (d / "voices.json").exists()
    status["lines"] = []
    if (d / "lines.csv").exists() and status.get("state") != "processing":
        check = json.loads((d / "check.json").read_text(encoding="utf-8")) if (d / "check.json").exists() else {}
        rows = dub.read_lines(d)
        if (rows and rows[0]["parts"] is None and job_langs(status)[0] == "ur"
                and status.get("state") in ("ready", "done", "error")):
            # A job from before pauses were tracked: find them once, so its lines can be
            # refit in parts without uploading again.
            with state_lock:
                dub.find_parts(d, rows)
                dub.write_lines(d, rows)
        slots = dub.line_slots(rows)
        rates = dub.pace_rates(rows, job_langs(status)[1])
        turns = dub.read_json(d / "voices.json", {}).get("turns", [])
        # Word times: forced-aligned where found (exact), else Whisper's.
        timings = {**dub.read_json(d / "words.json", {}), **dub.read_json(d / dub.ALIGNED, {})}
        romans = dub.read_json(d / dub.ROMAN_SUBS, {})     # Urdu dub lines in Roman Urdu (see write_srt)
        streamer = status.get("streamer") or {}
        voice_classes = streamer.get("classes") or {} if streamer.get("on") else {}
        auto_kept = set(streamer.get("auto_kept") or []) if streamer.get("on") else set()
        # The page edits Urdu dub lines in Roman Urdu (the voice still reads the Urdu script).
        editable = dict(zip((r["id"] for r in rows), dub.roman_for_edit(
            [r["subtitle"] if dub.needs_roman(r["subtitle"]) else "" for r in rows], d / dub.ROMAN_SUBS, fetch=False)))
        for r in rows:
            status["lines"].append({
                "id": int(r["id"]), "start": r["start"], "end": r["end"],
                "english": r["source_text"], "subtitle": r["subtitle"], "speaker": r["speaker"],
                "roman": r["roman"], "tag": r["tag"], "accent": r["accent"],
                "keep": bool(r["keep"]),
                "voice_class": voice_classes.get(str(r["id"])),
                "auto_kept": int(r["id"]) in auto_kept,
                "subtitle_roman": romans.get(dub.plain(r["subtitle"])),
                "subtitle_roman_edit": editable.get(r["id"]) if dub.needs_roman(r["subtitle"]) else None,
                "check": check.get(r["id"]),
                "voices": voices_hint(r, turns, timings.get(r["id"])),
                # For the timing meter: how long the actor spoke (without pauses inside
                # the line), how long the line may run, and the dub's pace (syllables/s).
                "seconds": round(dub.speaking_seconds(r), 2),
                # Pauses inside the line: the dub is written as one part per entry, joined by " | ".
                "parts": [[s, e] for s, e, _ in r["parts"] or []],
                # The dub text one piece per part (a text not cut yet: cut by length as a preview;
                # Generate cuts it by meaning).
                "pieces": dub.split_parts(dub.parts_text(r, r["subtitle"])[0]) if r["parts"] else None,
                "pieces_preview": bool(r["parts"]) and dub.parts_text(r, r["subtitle"])[0] != r["subtitle"],
                # Words the actor stretched or stressed (the English marks them ~word~ / *word*).
                "effects": r["effects"] or [],
                "slot": round(slots[r["id"]], 2),
                "rate": round(rates[r["id"]], 2),
                "dub": line_dub(d, r["id"]),
            })
        status["timing"] = {"faster": dub.FASTER, "slower": dub.SLOWER, "max_speedup": dub.MAX_SPEEDUP}
    if status.get("stage") == "synth":
        status["progress"] = synth_progress(d)
    status["voice_models"] = VOICE_MODELS
    status["source"], status["target"] = job_langs(status)
    return status


def line_dub(d, line_id):
    """This line's generated audio (also a take the check rejected, to hear why)."""
    for folder in ("lines", "rejected"):
        f = d / folder / f"line_{line_id}.wav"
        if f.exists():
            return {"url": f"/dub/jobs/{d.name}/lines/{line_id}/dub.wav?v={int(f.stat().st_mtime)}",
                    "rejected": folder == "rejected"}
    return None


def voices_hint(row, turns, timed):
    """Two voices in this line? Adds `split_after`: how many words come before the
    second voice starts, as a suggested split point (when word timings exist)."""
    hint = dub.line_voices(row, turns)
    if hint and timed and len(timed) == len(row["source_text"].split()):
        before = sum(1 for _, start, _ in timed if start < hint["second_at"] - 0.05)
        if 0 < before < len(timed):
            hint["split_after"] = before
    return hint


def synth_progress(d):
    """Count `line N ...` messages logged by the current synth run."""
    text = (d / "job.log").read_text(encoding="utf-8", errors="replace") if (d / "job.log").exists() else ""
    current = text.rsplit("=== synth ===", 1)[-1]
    done = len(re.findall(r" INFO line \d+ ", current))
    total = load_status(d).get("synth_total") or 0
    return {"done": done, "total": total}


@app.post("/dub/jobs/{job_id}/streamer")
def set_streamer(job_id: str, payload: dict = Body(default={})):
    """{"on": bool, "label": "SPEAKER_01"?}: Streamer only on or off, or another voice as the streamer."""
    d = job_dir(job_id)
    status = load_status(d)
    if status.get("state") not in ("ready", "done", "error") or not (d / "lines.csv").exists():
        raise HTTPException(409, "This job is still busy.")
    info = apply_streamer(d, on=bool(payload.get("on", True)), label=payload.get("label"))
    if info.get("on") and info.get("error"):
        raise HTTPException(409, info["error"])
    target = job_langs(load_status(d))[1]
    dub.write_srt(d, dub.read_lines(d), f"{d.name}_{target}.srt")
    save_status(d, needs_mix=True if status.get("generated") else status.get("needs_mix"))
    return get_job(job_id)


@app.post("/dub/jobs/{job_id}/removed-subs")
def set_removed_subs(job_id: str, payload: dict = Body(default={})):
    """{"on": bool}: subtitles for lines removed from the dub too (off by default)."""
    d = job_dir(job_id)
    status = load_status(d)
    if status.get("state") not in ("ready", "done", "error") or not (d / "lines.csv").exists():
        raise HTTPException(409, "This job is still busy.")
    save_status(d, subs_removed=bool(payload.get("on")))
    dub.write_srt(d, dub.read_lines(d), f"{d.name}_{job_langs(status)[1]}.srt")
    # The subtitles inside the video change at the next build.
    save_status(d, needs_mix=True if status.get("generated") else status.get("needs_mix"))
    return get_job(job_id)


@app.post("/dub/jobs/{job_id}/generate")
def generate(job_id: str, payload: Any = Body(default=None)):
    """Body: {"edits": [{"id", "subtitle"?, "speaker"?}...], "voice_model": "omnivoice"|"xtts"}
    (a bare list of edits is accepted too)."""
    payload = payload or {}
    edits = payload if isinstance(payload, list) else payload.get("edits", [])
    voice_model = (payload.get("voice_model") if isinstance(payload, dict) else None) or VOICE_MODELS[0]
    # Stretch/stress words like the actor (lines whose English has ~word~ or *word* marks).
    word_effects = bool(payload.get("word_effects", True)) if isinstance(payload, dict) else True
    # Back-to-back lines of one speaker in one take (see dub.speaker_turns_for).
    turns = bool(payload.get("turns", True)) if isinstance(payload, dict) else True
    # The job's accent: "clear" English, "british"/"american"/... (clear English with that accent),
    # or "actor" (cloned straight from the actor's Urdu clip). A line's own accent wins.
    accent = (payload.get("accent") if isinstance(payload, dict) else None) or "actor"
    accent = "clear" if accent == "english" else accent
    if accent not in ACCENTS:
        raise HTTPException(400, f"Unknown accent {accent!r}; use one of: {', '.join(ACCENTS)}")
    # "Dub this line": just these lines, no final video yet.
    line_ids = payload.get("lines") if isinstance(payload, dict) else None
    if voice_model not in VOICE_MODELS:
        raise HTTPException(400, f"Unknown voice model {voice_model!r}; available: {', '.join(VOICE_MODELS)}")
    d = job_dir(job_id)
    status = load_status(d)
    if status.get("state") not in ("ready", "done", "error") or not (d / "lines.csv").exists():
        raise HTTPException(409, "This job is still busy.")

    ai = payload.get("ai") if isinstance(payload, dict) else None
    if ai in AIS and status.get("engine") in AIS and status.get("engine") != engine_for(ai):
        save_status(d, engine=engine_for(ai))            # the page's AI choice, for lines written from now on
        status = load_status(d)
    rows = dub.read_lines(d)
    by_id = {int(r["id"]): r for r in rows}
    roman_edits = {}
    manual_keeps = {}
    for e in edits:
        roman = (e.get("subtitle_roman") or "").strip() if isinstance(e, dict) else ""
        r = by_id.get(int(e.get("id", -1))) if roman else None
        if r is not None:
            shown = dub.roman_for_edit([r["subtitle"]], d / dub.ROMAN_SUBS, fetch=False)[0]
            if roman != (shown or "").strip():           # changed: the voice needs it in Urdu script
                known = dub.read_json(d / ROMAN_SOURCES, {}).get(roman)
                if known:                                # an AI suggestion kept as it is: its own Urdu
                    e["subtitle"] = known
                else:
                    roman_edits[int(e["id"])] = (e, roman)
    if roman_edits:
        try:
            urdu = dub.urdu_from_roman([roman for _, roman in roman_edits.values()], d / dub.ROMAN_SUBS)
        except RuntimeError as err:
            raise HTTPException(502, f"Could not turn the Roman Urdu into Urdu script for the voice: {err}")
        for (e, _), text in zip(roman_edits.values(), urdu):
            e["subtitle"] = text
    if line_ids is not None:
        try:
            line_ids = {int(i) for i in line_ids}
        except (TypeError, ValueError):
            raise HTTPException(400, "lines must be a list of line ids.")
        if not line_ids or not line_ids <= set(by_id):
            raise HTTPException(400, "Unknown line.")
    changed, recast = set(), set()
    for e in edits:
        r = by_id.get(int(e.get("id", -1)))
        if r is None:
            continue
        text = (e.get("subtitle") or "").strip()
        if text and text != r["subtitle"].strip():
            r["subtitle"] = text
            r["target_text"] = ""          # the translate stage converts it for the voice model
            changed.add(int(r["id"]))
        tag = e.get("tag")
        if tag is not None:
            tag = tag.strip()
            if tag and tag not in dub.SOUND_TAGS:
                raise HTTPException(400, f"Unknown sound: {tag}")
            if tag != r["tag"]:
                r["tag"] = tag
                changed.add(int(r["id"]))
        keep = e.get("keep")
        if keep is not None:                 # "Remove from dub": the original video plays here
            r["keep"] = "1" if keep else ""
            manual_keeps[int(r["id"])] = bool(keep)
        accent_edit = e.get("accent")
        if accent_edit is not None:
            accent_edit = accent_edit.strip()
            if accent_edit and accent_edit not in dub.ACCENTS:
                raise HTTPException(400, f"Unknown accent: {accent_edit}")
            if accent_edit != r["accent"]:
                r["accent"] = accent_edit
                changed.add(int(r["id"]))
        speaker = e.get("speaker")
        if line_ids is not None:
            speaker = None                 # a speaker change redoes all their lines: use Generate
        if speaker is not None and speaker.strip() != r["speaker"].strip():
            recast |= {r["speaker"].strip(), speaker.strip()}
            r["speaker"] = speaker.strip()
            changed.add(int(r["id"]))
    if manual_keeps and (status.get("streamer") or {}).get("on"):
        info = dict(status["streamer"])
        info["manual"] = {**(info.get("manual") or {}), **{str(k): v for k, v in manual_keeps.items()}}
        info["auto_kept"] = [i for i in info.get("auto_kept") or [] if i not in manual_keeps]
        save_status(d, streamer=info)
    # A speaker's voice profile is built from their lines, so when lines move between
    # speakers, every line of those speakers is redone with the new profile.
    recast.discard("")
    changed |= {int(r["id"]) for r in rows if r["speaker"].strip() in recast}
    # Lines with pauses whose text is not yet one piece per part of the actor (older jobs, an edit
    # typed in one piece): redone, and the synth stage cuts them at the actor's pauses first.
    changed |= {int(r["id"]) for r in rows if dub.parts_text(r, r["subtitle"])[0] != r["subtitle"]}
    dub.write_lines(d, rows)
    # Lines tagged "skip" keep the original voice.
    skipped = {int(r["id"]) for r in rows if dub.keeps_original(r)}
    # Their takes are set aside (removed/), not deleted: a line put back gets its take back.
    aside = d / "removed"
    for i in skipped:
        take = d / "lines" / f"line_{i}.wav"
        if take.exists():
            aside.mkdir(exist_ok=True)
            take.replace(aside / take.name)
        (d / "rejected" / f"line_{i}.wav").unlink(missing_ok=True)
    for take in (list(aside.glob("line_*.wav")) if aside.exists() else []):
        i = int(take.stem.split("_")[1])
        if i not in skipped and not (d / "lines" / take.name).exists():
            take.replace(d / "lines" / take.name)
    changed -= skipped
    if line_ids is not None:
        only = sorted(line_ids - skipped)
        if not only:
            raise HTTPException(400, "This line keeps the original voice: it is removed from the dub, "
                                     "already in English, or marked as a song.")
        save_status(d, state="generating", stage="queued", error=None, synth_total=len(only),
                    voice_model=voice_model, line_run=only)
        jobs.put((d, "generate", (only, voice_model, word_effects, False, accent, turns)))
        return get_job(job_id)
    if bool(status.get("word_effects_used", False)) != word_effects:
        # Switching word effects on or off: redo the lines that have marked words.
        changed |= {int(r["id"]) for r in rows if dub.effect_marks(r["subtitle"])} - skipped
    if ("turns_used" in status and bool(status["turns_used"]) != turns) or \
            (turns and status.get("generated") and status.get("turns_version") != dub.TURNS_VERSION):
        # Switching one take per turn, or lines made before its latest rules: redo the lines that
        # are spoken in one take with others or in parts (single lines stay).
        changed |= dub.one_take_ids(rows) - skipped

    # If lines exist from an earlier (or interrupted) run, only redo what changed,
    # what the check rejected, and what is still missing.
    only = None
    if (status.get("voice_model_used") and status["voice_model_used"] != voice_model) or \
            (used_accent(status) and used_accent(status) != accent):
        # Switching voice model or accent: every line is redone, so earlier check results no longer apply.
        for f in (d / "rejected").glob("line_*.wav"):
            f.unlink()
        (d / "check.json").unlink(missing_ok=True)
        done = set()
    else:
        done = {int(p.stem.split("_")[1]) for p in (d / "lines").glob("line_*.wav")}
    if done:
        rejected = {int(p.stem.split("_")[1]) for p in (d / "rejected").glob("line_*.wav")}
        missing = {int(r["id"]) for r in rows if r["target_text"].strip() or r["subtitle"].strip()} - done - skipped
        if status.get("needs_mix"):
            # Lines were dubbed one at a time: build the video from them as they are. A
            # line that failed its check is retried with "Dub this line again", not here.
            missing -= rejected
            rejected = set()
        # An empty list means every line is already done: just re-mix.
        only = sorted(changed | rejected | missing)
    total = len(only) if only is not None else sum(1 for r in rows if (r["target_text"].strip() or r["subtitle"].strip())
                                                   and int(r["id"]) not in skipped)

    save_status(d, state="generating", stage="queued", error=None, synth_total=total, voice_model=voice_model)
    jobs.put((d, "generate", (only, voice_model, word_effects, True, accent, turns)))
    return get_job(job_id)


@app.post("/dub/jobs/{job_id}/split")
def split(job_id: str, payload: dict = Body(...)):
    """Split one line in two, e.g. when two people speak in it. Body: {"id", "after"}:
    the split comes after that many words. Both parts get a fresh translation."""
    d = job_dir(job_id)
    status = load_status(d)
    if status.get("state") not in ("ready", "done", "error") or not (d / "lines.csv").exists():
        raise HTTPException(409, "This job is still busy.")
    try:
        with state_lock:
            new_id, needs_translation = dub.split_line(d, int(payload.get("id", -1)), int(payload.get("after", 0)))
    except ValueError as e:
        raise HTTPException(400, str(e))
    if needs_translation:
        source, target = job_langs(status)
        try:
            dub.cmd_translate(argparse.Namespace(name=d.name, source=source, subtitles=target, target=None,
                                                 engine=status.get("engine", "google")))
        except Exception as e:
            log.warning("translating split line failed: %s", e)
    dub.write_srt(d, dub.read_lines(d), f"{d.name}_{job_langs(status)[1]}.srt")
    return {**get_job(job_id), "new_id": new_id}


ROMAN_SOURCES = "roman_sources.json"    # Roman suggestion shown on the page -> the Urdu it came from


def remember_roman(d, pairs):
    with state_lock:
        known = dub.read_json(d / ROMAN_SOURCES, {})
        known.update(pairs)
        (d / ROMAN_SOURCES).write_text(json.dumps(known, ensure_ascii=False, indent=1), encoding="utf-8")


@app.post("/dub/jobs/{job_id}/fit")
def fit(job_id: str, payload: dict = Body(...)):
    """Rewrite lines with Gemini to fit the actor's timing. Nothing is saved: the page
    shows the suggestions as edits you can keep, change or undo.
    Body: {"lines": [{"id", "subtitle"}...], "instruction": "optional extra style notes"}"""
    d = job_dir(job_id)
    if not (d / "lines.csv").exists():
        raise HTTPException(409, "No subtitles yet.")
    texts = {int(l["id"]): (l.get("subtitle") or "").strip() for l in payload.get("lines", []) if "id" in l}
    if not texts:
        raise HTTPException(400, "No lines to fit.")
    rows = dub.read_lines(d)
    results = {}
    ids = sorted(texts)
    status = load_status(d)
    ai = payload.get("ai") if payload.get("ai") in AIS else job_ai(status)
    provider = engine_for(ai) if engine_for(ai) in AIS else None
    try:
        if payload.get("whole"):
            # "Rewrite whole script": these lines written again as one scene, in natural speech.
            results = dub.adapt_lines(rows, ids, *job_langs(status), provider=provider,
                                      title=status.get("filename"), instruction=payload.get("instruction") or "")
        else:
            for i in range(0, len(ids), 15):         # batches keep each answer quick
                results.update(dub.fit_lines(rows, {j: texts[j] for j in ids[i:i + 15]},
                                             payload.get("instruction") or "", *job_langs(status),
                                             provider=provider, title=status.get("filename")))
    except RuntimeError as e:
        raise HTTPException(502, str(e))
    # Lines with pauses: each suggestion in one piece per part of the actor (cut by meaning).
    uncut = [int(k) for k, v in results.items()
             if int(k) in {int(r["id"]) for r in rows}
             and dub.parts_text(next(r for r in rows if int(r["id"]) == int(k)), v.get("text") or "")[1]]
    if uncut:
        trial = [{**r, "subtitle": results[int(r["id"])]["text"]} if int(r["id"]) in uncut else r for r in rows]
        dub.normalize_parts(trial, ids=set(uncut), use_ai=True, provider=provider)
        for r in trial:
            if int(r["id"]) in uncut:
                results[int(r["id"])]["text"] = r["subtitle"]
    urdu = {k: v for k, v in results.items() if dub.needs_roman(v.get("text") or "")}
    if urdu:                                  # shown and edited in Roman Urdu on the page
        for (k, v), roman in zip(urdu.items(), dub.roman_for_edit([v["text"] for v in urdu.values()],
                                                                  d / dub.ROMAN_SUBS)):
            v["roman"] = roman
        remember_roman(d, {v["roman"]: v["text"] for v in urdu.values() if v.get("roman")})
    return {"results": results}


@app.get("/dub/jobs/{job_id}/lines/{line_id}/{kind}.wav")
def line_audio(job_id: str, line_id: int, kind: str):
    """One line's audio: kind "dub" (the generated take) or "original" (the actor, with
    the background, cut from the clip)."""
    d = job_dir(job_id)
    if kind == "dub":
        dub_file = line_dub(d, line_id)
        if not dub_file:
            raise HTTPException(404, "This line has not been dubbed yet.")
        folder = "rejected" if dub_file["rejected"] else "lines"
        return FileResponse(d / folder / f"line_{line_id}.wav", media_type="audio/wav")
    if kind != "original":
        raise HTTPException(404, "Not found")
    row = next((r for r in dub.read_lines(d) if int(r["id"]) == line_id), None)
    if row is None:
        raise HTTPException(404, "Unknown line")
    cut = d / "preview" / f"original_{line_id}_{row['start']:.2f}_{row['end']:.2f}.wav"
    if not cut.exists():
        cut.parent.mkdir(exist_ok=True)
        info = sf.info(str(d / "audio.wav"))
        a = max(0, int((row["start"] - 0.15) * info.samplerate))
        b = int((row["end"] + 0.25) * info.samplerate)
        audio, sr = sf.read(str(d / "audio.wav"), start=a, stop=b)
        sf.write(str(cut), audio, sr)
    return FileResponse(cut, media_type="audio/wav")


@app.get("/dub/jobs/{job_id}/files/{filename}")
def get_file(job_id: str, filename: str):
    d = job_dir(job_id)
    allowed = {p.rsplit("/", 1)[-1] for p in outputs(d).values()}
    if filename not in allowed:
        raise HTTPException(404, "File not found")
    return FileResponse(d / filename, filename=filename)


@app.get("/dub/jobs/{job_id}/subtitles.vtt")
def get_vtt(job_id: str):
    d = job_dir(job_id)
    srt = d / f"{d.name}_{job_langs(load_status(d))[1]}.srt"
    if not srt.exists():
        raise HTTPException(404, "No subtitles yet")
    body = re.sub(r"(\d\d:\d\d:\d\d),(\d\d\d)", r"\1.\2", srt.read_text(encoding="utf-8"))
    return PlainTextResponse("WEBVTT\n\n" + body, media_type="text/vtt; charset=utf-8")


# Clipping (its own tab): find the best short clips in a long video, dub them, styled subtitles.
# Imported last: it uses this module's queue and helpers.
from clipping.api import router as clipping_router  # noqa: E402

app.include_router(clipping_router)
