"""Clipping: upload a 5-20 minute video, get the AI's best short clips, then dub one and/or burn
in styled subtitles. Part of the dubbing server (dubbing/api.py includes this router), so it shares
its port, its one-at-a-time job queue (the GPU only fits one model at a time) and Colab's link.

  GET  /dub/clips                               every clip job, newest first
  POST /dub/clips                               upload (video, language, provider, length, count)
  GET  /dub/clips/{id}                          status, the clips, their dubs and renders
  POST /dub/clips/{id}/suggest                  ask the AI again {provider, length, count, instruction,
                                                streamer_only}
  POST /dub/clips/{id}/clips/{n}/dub            {direction}: a normal dubbing job from clip n
  POST /dub/clips/{id}/clips/{n}/render         {audio, style, shape, size, position} -> mp4
  GET  /dub/clips/{id}/files/{name}             previews, thumbnails, rendered clips
"""
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, Body, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from clipping.langs import XLANGS
from dubbing import api as dub_api
from dubbing import dub

log = logging.getLogger("clipping")
router = APIRouter()

CLIPPER = Path(__file__).resolve().parent / "clipper.py"
CLIP_ID = re.compile(r"^clip_[0-9a-f]{8}$")
FILE_NAME = re.compile(r"^(preview_\d+\.mp4|thumb_\d+\.jpg|clip_\d+\.mp4|final_\d+_(original|dub|x[a-z]{2})\.mp4"
                       r"|xdub_\d+_[a-z]{2}\.(mp4|srt)|input\.[a-z0-9]{2,5})$")
MAX_SECONDS = float(os.environ.get("CLIP_MAX_SECONDS", 3 * 3600))   # 3 hours
MAX_UPLOAD_MB = float(os.environ.get("CLIP_MAX_UPLOAD_MB", 8000))     # a 3-hour 1080p video is a few GB
UPLOAD_ID = re.compile(r"^[0-9a-f]{16,40}$")
RECORD_MINUTES = (15, 30, 60)
MIN_SECONDS = 60
LANGS = ("ur", "en")
PROVIDERS = ("gemini", "openai")
LENGTHS = ("short", "medium", "long")
STYLES = ("highlight", "bold", "karaoke", "box")
SHAPES = ("original", "vertical", "face", "square")
SIZES = ("small", "medium", "large")
POSITIONS = ("bottom", "middle", "top")


def clips_dir():
    """Clip jobs live next to the dubbing jobs (on Colab: in Drive), in their own folder."""
    return Path(os.environ.get("CLIP_WORK_DIR") or dub.WORK_DIR / "clips")


def clip_dir(clip_id):
    if not CLIP_ID.match(clip_id) or not (clips_dir() / clip_id / "status.json").exists():
        raise HTTPException(404, "Unknown clip job")
    return clips_dir() / clip_id


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def run_clipper(d, step, *args, stage=None):
    """One clipper.py step as a subprocess (its models' memory is freed when it ends)."""
    if stage:
        dub_api.save_status(d, stage=stage)
    cmd = [sys.executable, "-X", "utf8", str(CLIPPER), step, "--dir", str(d), *map(str, args)]
    with open(d / "job.log", "a", encoding="utf-8") as logf:
        logf.write(f"\n=== {step} ===\n")
        logf.flush()
        proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=dub.ROOT,
                              env={**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
    if proc.returncode != 0:
        tail = (d / "job.log").read_text(encoding="utf-8", errors="replace").rsplit(f"=== {step} ===", 1)[-1]
        last = next((l.strip() for l in reversed(tail.splitlines()) if l.strip()), "")
        if last and "Error" not in last and not last.startswith(("File ", "raise ", "^")):
            raise RuntimeError(last)
        raise RuntimeError(f"Clipping step '{step}' failed; see job.log in {d.name}")


# ---------------------------------------------------------------- work (run by the dubbing worker)

def process_clips(d, analyze=True):
    """Upload: transcribe, ask the AI, cut previews. Ask again: the last two only."""
    st = dub_api.load_status(d)
    if analyze:
        run_clipper(d, "analyze", "--language", st["language"], stage="analyze")
    if st.get("streamer_only") and needs_voices(d):
        run_clipper(d, "voices", stage="voices")          # once per video; never fails the job
    run_clipper(d, "suggest", "--provider", st["provider"], "--length", st["length"], "--count", st["count"],
                f"--instruction={st.get('instruction') or ''}", stage="suggest")   # one argument: text may start with "-"
    run_clipper(d, "cut", stage="cut")
    data = read_json(d / "clips.json", {})
    dub_api.save_status(d, state="ready", stage=None, error=None, provider_used=data.get("provider"),
                        clips_made=len(data.get("clips", [])), dubs={}, renders={}, xdubs={})


def needs_voices(d):
    """Streamer only needs who-speaks-when on the whole video: not found yet, or it could not run
    before (no HF_TOKEN then) and may now."""
    v = read_json(d / "voices.json")
    return v is None or bool(v.get("unavailable"))


def streamer_summary(d):
    """Streamer only, for the page: how many voices, the streamer's share, sentences left as game audio."""
    v = read_json(d / "voices.json")
    if v is None:
        return {"on": True}
    if v.get("error"):
        return {"on": True, "error": v["error"]}
    talk = v.get("talk") or {}
    classes = (v.get("classes") or {}).values()
    return {"on": True, "voices": len(talk), "share": round(talk.get(v.get("label"), 0) / (sum(talk.values()) or 1), 2),
            "game_lines": sum(c == "other" for c in classes), "lines": len(classes)}


def clip_voices(d, c):
    """The whole video's speaker turns inside clip c, on the clip's own clock, for its dubbing job,
    so the streamer stays the streamer there. None without Streamer only or speaker turns."""
    v = read_json(d / "voices.json") or {}
    if not dub_api.load_status(d).get("streamer_only") or not v.get("turns") or not v.get("label"):
        return None
    length = c["end"] - c["start"]
    turns = [[round(max(0.0, a - c["start"]), 2), round(min(length, b - c["start"]), 2), who]
             for a, b, who in v["turns"] if b > c["start"] and a < c["end"]]
    turns = [t for t in turns if t[1] > t[0]]
    if not any(t[2] == v["label"] for t in turns):
        return None          # the streamer is not heard in this clip: Video Dubbing finds the voices itself
    return {"from": "clipping", "label": v["label"], "turns": turns}


def process_render(d, n, opts):
    """Burn styled subtitles into clip n (original voice, or its dub). A failed render is shown
    on that clip; the clip job itself stays usable."""
    key = f"{n}_{opts['audio']}"
    try:
        args = ["--clip", n, "--audio", opts["audio"], "--style", opts["style"], "--shape", opts["shape"],
                "--size", opts["size"], "--position", opts["position"]]
        if opts["audio"] == "dub":
            args += ["--dub-dir", opts["dub_dir"], "--dub-video", opts["dub_video"], "--dub-lang", opts["dub_lang"]]
        set_render(d, key, state="working", error=None)
        run_clipper(d, "render", *args)
        set_render(d, key, state="done", error=None, finished=time.time(),
                   options={k: opts[k] for k in ("style", "shape", "size", "position")})
    except Exception as e:                                # noqa: BLE001  (shown on the clip)
        log.exception("render %s of %s failed", key, d.name)
        set_render(d, key, state="error", error=str(e))


def process_xdub(d, n, lang, provider):
    """Quick dub of clip n into `lang` (clipping/xdub.py). A failure shows on that clip only."""
    key = f"{n}_{lang}"
    try:
        set_entry(d, "xdubs", key, state="working", error=None)
        run_clipper(d, "xdub", "--clip", n, "--lang", lang, "--provider", provider)
        set_entry(d, "xdubs", key, state="done", error=None, finished=time.time())
    except Exception as e:                                # noqa: BLE001  (shown on the clip)
        log.exception("quick dub %s of %s failed", key, d.name)
        set_entry(d, "xdubs", key, state="error", error=str(e))


def set_entry(d, field, key, **changes):
    """Update one entry of a per-clip dict in the status ("renders", "xdubs")."""
    with dub_api.state_lock:
        st = dub_api.load_status(d)
        entries = st.get(field) or {}
        entries[key] = {**entries.get(key, {}), **changes}
    dub_api.save_status(d, **{field: entries})


def set_render(d, key, **changes):
    with dub_api.state_lock:
        st = dub_api.load_status(d)
        renders = st.get("renders") or {}
        renders[key] = {**renders.get(key, {}), **changes}
    dub_api.save_status(d, renders=renders)


def set_dub(d, n, job_id):
    with dub_api.state_lock:
        st = dub_api.load_status(d)
        dubs = st.get("dubs") or {}
        dubs[str(n)] = job_id
    dub_api.save_status(d, dubs=dubs)


# ---------------------------------------------------------------- startup

def mark_interrupted():
    if not clips_dir().exists():
        return
    for folder in uploads_dir().glob("*") if uploads_dir().exists() else []:
        if time.time() - folder.stat().st_mtime > 86400:          # a day old: never finished
            shutil.rmtree(folder, ignore_errors=True)
    for f in clips_dir().glob("clip_*/status.json"):
        st = read_json(f, {})
        changes = {}
        if st.get("state") in ("queued", "processing"):
            changes.update(state="error", error="Interrupted by a restart. Upload the video again.")
            if (f.parent / "transcript.json").exists():
                changes["error"] = "Interrupted by a restart. Click Ask again to get the clips."
        renders = st.get("renders") or {}
        stuck = {k: {**v, "state": "error", "error": "Interrupted by a restart: render again."}
                 for k, v in renders.items() if v.get("state") in ("queued", "working")}
        if stuck:
            changes["renders"] = {**renders, **stuck}
        xdubs = st.get("xdubs") or {}
        stuck = {k: {**v, "state": "error", "error": "Interrupted by a restart: dub again."}
                 for k, v in xdubs.items() if v.get("state") in ("queued", "working")}
        if stuck:
            changes["xdubs"] = {**xdubs, **stuck}
        if changes:
            dub_api.save_status(f.parent, **changes)


router.add_event_handler("startup", mark_interrupted)


# ---------------------------------------------------------------- endpoints

@router.get("/dub/clips")
def list_clip_jobs():
    out = []
    for f in clips_dir().glob("clip_*/status.json") if clips_dir().exists() else []:
        st = read_json(f)
        if not st or not CLIP_ID.match(f.parent.name):
            continue
        out.append({"id": f.parent.name, "filename": st.get("filename") or f.parent.name,
                    "state": st.get("state"), "created": st.get("created"), "updated": st.get("updated"),
                    "clips": st.get("clips_made") or 0})
    out.sort(key=lambda j: j["updated"] or j["created"] or 0, reverse=True)
    return out


def recordings_dir():
    """Live recordings by name, next to the jobs (on Colab: in Drive; on Kaggle: saved with the jobs)."""
    return clips_dir().parent / "recordings"


def keep_recording(dest, title):
    """A named copy of a live recording in recordings_dir(). A hard link where the drive allows it
    (no extra space), a real copy otherwise (Google Drive)."""
    folder = recordings_dir()
    folder.mkdir(parents=True, exist_ok=True)
    name = dub_api.link_filename(f"{time.strftime('%Y-%m-%d %H-%M')} {title}")     # date first: long titles are cut
    target = folder / name
    try:
        os.link(dest, target)
    except OSError:
        shutil.copy2(dest, target)
    log.info("Live recording kept as %s", target)
    return target


def uploads_dir():
    return clips_dir() / "_uploads"


@router.post("/dub/clips/upload/{upload_id}")
async def upload_piece(upload_id: str, index: int = Form(...), chunk: UploadFile = File(...)):
    """One piece of a big video (the page sends videos over ~40 MB in pieces: Colab's and Kaggle's
    link takes at most 100 MB per request). The pieces are joined by POST /dub/clips."""
    if not UPLOAD_ID.match(upload_id) or not 0 <= index < 10000:
        raise HTTPException(400, "Bad upload piece.")
    folder = uploads_dir() / upload_id
    folder.mkdir(parents=True, exist_ok=True)
    so_far = sum(f.stat().st_size for f in folder.glob("*.part"))
    tmp = folder / f"{index:05d}.tmp"
    with open(tmp, "wb") as f:
        while data := await chunk.read(1 << 20):
            so_far += len(data)
            if so_far > MAX_UPLOAD_MB * (1 << 20):
                f.close()
                shutil.rmtree(folder, ignore_errors=True)
                raise HTTPException(413, f"The video is larger than {MAX_UPLOAD_MB / 1000:.0f} GB.")
            f.write(data)
    tmp.replace(folder / f"{index:05d}.part")
    return {"ok": True, "index": index}


def join_pieces(upload_id, dest):
    folder = uploads_dir() / upload_id
    parts = sorted(folder.glob("*.part"))
    if not UPLOAD_ID.match(upload_id) or not parts:
        raise HTTPException(400, "The upload is missing; choose the video again.")
    with open(dest, "wb") as out:
        for part in parts:
            with open(part, "rb") as f:
                shutil.copyfileobj(f, out, 1 << 22)
    shutil.rmtree(folder, ignore_errors=True)


@router.post("/dub/clips")
async def create_clip_job(video: UploadFile | None = File(None), language: str = Form("ur"),
                          provider: str = Form("openai"), length: str = Form("medium"),
                          count: int = Form(4), instruction: str = Form(""), link: str = Form(""),
                          start: str = Form(""), end: str = Form(""), record: int = Form(0),
                          upload_id: str = Form(""), filename: str = Form(""),
                          streamer_only: bool = Form(False)):
    """A video file (or `upload_id` of one sent in pieces), or a link: the whole video, the part
    `start`-`end` of it, or `record` minutes of a live stream."""
    if language not in LANGS:
        raise HTTPException(400, f"Unknown language {language!r}; use one of: {', '.join(LANGS)}")
    if provider not in PROVIDERS:
        raise HTTPException(400, f"Unknown AI {provider!r}; use one of: {', '.join(PROVIDERS)}")
    if length not in LENGTHS:
        raise HTTPException(400, f"Unknown clip length {length!r}")
    count = max(1, min(6, int(count)))
    link = link.strip()
    has_file = (video is not None and video.filename) or upload_id
    if not has_file and not link:
        raise HTTPException(400, "Choose a video file or paste a video link.")
    if link and not dub_api.LINK.match(link):
        raise HTTPException(400, "That does not look like a link (it should start with https://).")
    try:
        t0, t1 = dub_api.parse_time(start), dub_api.parse_time(end)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if record and record not in RECORD_MINUTES:
        raise HTTPException(400, f"Record {', '.join(map(str, RECORD_MINUTES))} minutes.")
    if t0 is not None or t1 is not None:
        t0 = t0 or 0.0
        if t1 is None:
            t1 = t0 + MAX_SECONDS
        if t1 - t0 < MIN_SECONDS:
            raise HTTPException(400, f"The part must be at least {MIN_SECONDS // 60} minute long.")
        if t1 - t0 > MAX_SECONDS:
            raise HTTPException(400, f"The part is {(t1 - t0) / 60:.0f} minutes; the limit is {MAX_SECONDS / 60:.0f}.")
    clip_id = f"clip_{uuid.uuid4().hex[:8]}"
    d = clips_dir() / clip_id
    d.mkdir(parents=True)
    settings = dict(language=language, provider=provider, length=length, count=count,
                    instruction=instruction.strip()[:500], streamer_only=bool(streamer_only))
    if link and not has_file:
        dub_api.save_status(d, id=clip_id, filename=link, link=link, duration=None, input_file=None, **settings,
                            state="processing", stage="record" if record else "download", record=record or None,
                            part=[t0, t1] if t0 is not None else None, error=None, created=time.time())
        threading.Thread(target=fetch_link_clips, args=(d, link, t0, t1, record), daemon=True).start()
        return get_clip_job(clip_id)
    name = (video.filename if video is not None and video.filename else filename) or "video.mp4"
    ext = os.path.splitext(name)[1].lower()
    if not ext or not ext[1:].isalnum() or len(ext) > 6:
        ext = ".mp4"
    dest = d / f"input{ext}"
    if upload_id:
        try:
            join_pieces(upload_id, dest)
        except HTTPException:
            shutil.rmtree(d, ignore_errors=True)
            raise
    else:
        size = 0
        with open(dest, "wb") as f:
            while chunk := await video.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD_MB * (1 << 20):
                    f.close()
                    shutil.rmtree(d, ignore_errors=True)
                    raise HTTPException(413, f"The video is larger than {MAX_UPLOAD_MB / 1000:.0f} GB.")
                f.write(chunk)
    try:
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "csv=p=0", str(dest)], capture_output=True, text=True, check=True)
        duration = float(probe.stdout.strip())
    except (subprocess.CalledProcessError, ValueError):
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, "That file is not a readable video.")
    if not dub.has_video(dest):
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, "Clipping needs a video (this file has only sound).")
    if duration > MAX_SECONDS or duration < MIN_SECONDS:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, f"The video is {duration / 60:.1f} minutes long; clipping takes "
                                 f"{MIN_SECONDS // 60} minute to {MAX_SECONDS / 3600:.0f} hours. For a longer video, "
                                 "paste its link with a From / To part.")
    dub_api.save_status(d, id=clip_id, filename=name, duration=round(duration, 1),
                        input_file=dest.name, **settings,
                        state="processing", stage="queued", error=None, created=time.time())
    dub_api.jobs.put((d, process_clips, ()))
    return get_clip_job(clip_id)


def fetch_link_clips(d, url, start=None, end=None, record=0):
    """In a thread: download the linked video (or a part of it, or record a live stream), check
    it, then queue the clip job."""
    def progress(fraction):
        (d / "progress.txt").write_text(f"{fraction:.3f}", encoding="utf-8")
    try:
        if record:
            dest, title = dub_api.record_live(url, d, record, progress)
            try:
                kept = keep_recording(dest, title)
                dub_api.save_status(d, recording=str(kept))
            except OSError as e:                       # the clip job still goes on
                log.warning("could not keep a named copy of the recording: %s", e)
        elif start is not None:
            dest, title = dub_api.download_range(url, d, start, end, MAX_SECONDS, progress)
        else:
            dest, title = dub_api.download_link(url, d, MAX_SECONDS)
        (d / "progress.txt").unlink(missing_ok=True)
        duration = dub_api.probe_seconds(dest)
        if not dub.has_video(dest):
            raise RuntimeError("That link has only sound; clipping needs a video.")
        if duration < MIN_SECONDS or duration > MAX_SECONDS:
            raise RuntimeError(f"The video is {duration / 60:.1f} minutes long; clipping takes "
                               f"{MIN_SECONDS // 60} minute to {MAX_SECONDS / 3600:.0f} hours. For a longer video, "
                               "use From / To.")
        dub_api.save_status(d, filename=dub_api.link_filename(title), duration=round(duration, 1),
                            input_file=dest.name, stage="queued")
        dub_api.jobs.put((d, process_clips, ()))
    except Exception as e:                      # noqa: BLE001  (shown on the page)
        log.warning("link %s failed: %s", url, e)
        dub_api.save_status(d, state="error", stage=None, error=str(e))


@router.get("/dub/clips/{clip_id}")
def get_clip_job(clip_id: str):
    d = clip_dir(clip_id)
    st = dub_api.load_status(d)
    data = read_json(d / "clips.json", {}) if st.get("state") != "processing" else {}
    base = f"/dub/clips/{clip_id}/files"
    renders = st.get("renders") or {}
    dubs = st.get("dubs") or {}
    clips = []
    for c in data.get("clips", []):
        n = c["n"]
        item = {k: c[k] for k in ("n", "start", "end", "title", "hook", "reason", "score", "text")}
        item["preview"] = f"{base}/preview_{n}.mp4" if (d / f"preview_{n}.mp4").exists() else None
        item["thumb"] = f"{base}/thumb_{n}.jpg" if (d / f"thumb_{n}.jpg").exists() else None
        job_id = dubs.get(str(n))
        item["dub"] = dub_summary(job_id) if job_id else None
        item["xdubs"] = {}
        for key, x in (st.get("xdubs") or {}).items():
            num, lang = key.split("_", 1)
            if num == str(n):
                video, srt = d / f"xdub_{n}_{lang}.mp4", d / f"xdub_{n}_{lang}.srt"
                done = x.get("state") == "done" and video.exists()
                item["xdubs"][lang] = {**x, "video": f"{base}/{video.name}?v={int(video.stat().st_mtime)}" if done else None,
                                       "srt": f"{base}/{srt.name}" if done and srt.exists() else None}
        item["renders"] = {}
        for key in renders:
            num, audio = key.split("_", 1)
            if num != str(n):
                continue
            r = renders[key]
            if r:
                f = d / f"final_{n}_{audio}.mp4"
                item["renders"][audio] = {**r, "url": f"{base}/{f.name}?v={int(f.stat().st_mtime)}"
                                          if r.get("state") == "done" and f.exists() else None}
        clips.append(item)
    st["clips"] = clips
    if st.get("streamer_only"):
        st["streamer"] = streamer_summary(d)
    if st.get("stage") in ("analyze", "voices", "record", "download"):
        try:
            st["progress"] = float((d / "progress.txt").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            st["progress"] = None
    st["queue_position"] = dub_api.jobs.qsize()
    st["languages"] = {code: x["name"] for code, x in XLANGS.items()}
    source = d / (st.get("input_file") or "-")
    st["input_url"] = f"{base}/{source.name}" if st.get("input_file") and source.exists() else None
    st["providers"] = {p: bool(os.environ.get(k)) for p, k in (("gemini", "GEMINI_API_KEY"),
                                                                ("openai", "OPENAI_API_KEY"))}
    return st


def dub_summary(job_id):
    """The state of a clip's dubbing job, for the clip card."""
    d = dub.WORK_DIR / job_id
    if not dub_api.JOB_ID.match(job_id) or not (d / "status.json").exists():
        return {"id": job_id, "state": "missing"}
    st = dub_api.load_status(d)
    target = st.get("target")
    video = d / f"{job_id}_{target}.mp4"
    return {"id": job_id, "state": st.get("state"), "stage": st.get("stage"), "error": st.get("error"),
            "target": target, "direction": st.get("direction"), "generated": bool(st.get("generated")),
            "video": f"/dub/jobs/{job_id}/files/{video.name}" if st.get("state") == "done" and video.exists() else None}


@router.post("/dub/clips/{clip_id}/suggest")
def suggest_again(clip_id: str, payload: dict = Body(default={})):
    d = clip_dir(clip_id)
    st = dub_api.load_status(d)
    if st.get("state") in ("processing", "queued"):
        raise HTTPException(409, "This video is still being worked on.")
    if not (d / "transcript.json").exists():
        raise HTTPException(409, "The video was not transcribed; upload it again.")
    changes = {}
    for key, allowed in (("provider", PROVIDERS), ("length", LENGTHS)):
        if payload.get(key) is not None:
            if payload[key] not in allowed:
                raise HTTPException(400, f"Unknown {key} {payload[key]!r}")
            changes[key] = payload[key]
    if payload.get("count") is not None:
        changes["count"] = max(1, min(6, int(payload["count"])))
    if payload.get("instruction") is not None:
        changes["instruction"] = str(payload["instruction"]).strip()[:500]
    if payload.get("streamer_only") is not None:
        changes["streamer_only"] = bool(payload["streamer_only"])
    dub_api.save_status(d, **changes, state="processing", stage="queued", error=None)
    dub_api.jobs.put((d, process_clips, (False,)))
    return get_clip_job(clip_id)


def ready_clip(clip_id, n):
    d = clip_dir(clip_id)
    st = dub_api.load_status(d)
    if st.get("state") != "ready":
        raise HTTPException(409, "The clips are not ready yet.")
    if not any(c["n"] == n for c in read_json(d / "clips.json", {}).get("clips", [])):
        raise HTTPException(404, "Unknown clip")
    return d, st


@router.post("/dub/clips/{clip_id}/clips/{n}/dub")
def dub_clip(clip_id: str, n: int, payload: dict = Body(default={})):
    """Clip n becomes a normal dubbing job: review its lines, accents, Remove from dub... in the
    Video Dubbing tab, then come back here for styled subtitles."""
    d, st = ready_clip(clip_id, n)
    direction = payload.get("direction") or ("ur-en" if st["language"] == "ur" else "en-ur")
    if direction not in dub_api.DIRECTIONS:
        raise HTTPException(400, f"Unknown direction {direction!r}")
    if dub_api.DIRECTIONS[direction][0] != st["language"]:
        raise HTTPException(400, "That dub direction does not start from this video's language.")
    try:
        run_clipper(d, "full", "--clip", n)
    except RuntimeError as e:
        raise HTTPException(500, f"Could not cut the clip: {e}")
    stem = Path(st.get("filename") or "video").stem
    c = next(c for c in read_json(d / "clips.json", {}).get("clips", []) if c["n"] == n)
    job_id = dub_api.queue_job_from_file(d / f"clip_{n}.mp4", f"{stem} - clip {n}.mp4", direction,
                                         ai=st.get("provider") or "openai", voices=clip_voices(d, c))
    set_dub(d, n, job_id)
    return get_clip_job(clip_id)


@router.post("/dub/clips/{clip_id}/clips/{n}/xdub")
def quick_dub(clip_id: str, n: int, payload: dict = Body(default={})):
    """Dub clip n into any language in clipping/langs.py: translated by the AI, spoken by OmniVoice
    in each speaker's cloned voice. No line review (that is the full Urdu <-> English dub)."""
    d, st = ready_clip(clip_id, n)
    lang = payload.get("lang") or ""
    if lang not in XLANGS:
        raise HTTPException(400, f"Unknown language {lang!r}")
    provider = payload.get("provider") or st.get("provider") or "openai"
    if provider not in PROVIDERS:
        raise HTTPException(400, f"Unknown AI {provider!r}")
    key = f"{n}_{lang}"
    if ((st.get("xdubs") or {}).get(key) or {}).get("state") in ("queued", "working"):
        raise HTTPException(409, "This clip is already being dubbed into that language.")
    set_entry(d, "xdubs", key, state="queued", error=None)
    dub_api.jobs.put((d, process_xdub, (n, lang, provider)))
    return get_clip_job(clip_id)


@router.post("/dub/clips/{clip_id}/clips/{n}/render")
def render_clip(clip_id: str, n: int, payload: dict = Body(default={})):
    d, st = ready_clip(clip_id, n)
    opts = {"audio": payload.get("audio") or "original", "style": payload.get("style") or "highlight",
            "shape": payload.get("shape") or "original", "size": payload.get("size") or "medium",
            "position": payload.get("position") or "bottom"}
    audios = ("original", "dub", *[f"x{code}" for code in XLANGS])
    for key, allowed in (("audio", audios), ("style", STYLES), ("shape", SHAPES),
                         ("size", SIZES), ("position", POSITIONS)):
        if opts[key] not in allowed:
            raise HTTPException(400, f"Unknown {key} {opts[key]!r}")
    if opts["audio"] == "dub":
        job_id = (st.get("dubs") or {}).get(str(n))
        info = dub_summary(job_id) if job_id else None
        if not info or info["state"] != "done" or not info["video"]:
            raise HTTPException(409, "Dub this clip and generate it first.")
        jd = dub.WORK_DIR / job_id
        opts.update(dub_dir=str(jd), dub_video=str(jd / f"{job_id}_{info['target']}.mp4"), dub_lang=info["target"])
    elif opts["audio"].startswith("x"):
        x = (st.get("xdubs") or {}).get(f"{n}_{opts['audio'][1:]}") or {}
        if x.get("state") != "done" or not (d / f"xdub_{n}_{opts['audio'][1:]}.mp4").exists():
            raise HTTPException(409, "Dub the clip into that language first.")
    key = f"{n}_{opts['audio']}"
    if ((st.get("renders") or {}).get(key) or {}).get("state") in ("queued", "working"):
        raise HTTPException(409, "This clip is already being rendered.")
    set_render(d, key, state="queued", error=None)
    dub_api.jobs.put((d, process_render, (n, opts)))
    return get_clip_job(clip_id)


@router.get("/dub/clips/{clip_id}/files/{name}")
def clip_file(clip_id: str, name: str):
    d = clip_dir(clip_id)
    if not FILE_NAME.match(name) or not (d / name).exists():
        raise HTTPException(404, "No such file")
    media = ("image/jpeg" if name.endswith(".jpg") else "text/plain; charset=utf-8" if name.endswith(".srt")
             else "video/mp4" if name.endswith(".mp4") else "application/octet-stream")
    st = dub_api.load_status(d)
    download = None
    if name.startswith(("final_", "xdub_")):
        download = f"{Path(st.get('filename') or 'clip').stem} - {name}"
    elif name.startswith("input."):                     # the full video, by its own name
        download = f"{Path(st.get('filename') or 'video').stem}{Path(name).suffix}"
    return FileResponse(d / name, media_type=media, filename=download)
