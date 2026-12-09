"""Clipping: find the best short clips in a longer video, cut them, and burn in styled subtitles.

Run by the dubbing server (clipping/api.py) one step at a time, like dub.py's stages, so each
model's memory is freed when its step ends. A clip job is a folder with input.<ext> in it.

  analyze --dir D --language ur|en                 audio.wav + Whisper words -> transcript.json
  voices  --dir D                                   Streamer only: who speaks when -> voices.json
  suggest --dir D --provider gemini|openai --count 4 --length short|medium|long   -> clips.json
  cut     --dir D                                   preview_N.mp4 + thumb_N.jpg per clip
  full    --dir D --clip N                          clip_N.mp4 (full quality, for dubbing/rendering)
  render  --dir D --clip N --audio original|dub [--dub-dir JOBDIR --dub-video MP4 --dub-lang en|ur]
          --style highlight|bold|karaoke|box --shape original|vertical|face|square
          --size small|medium|large --position bottom|middle|top     -> final_N_<audio>.mp4
"""
import argparse
import json
import logging
import math
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dubbing import dub  # noqa: E402  (settings, Whisper/Gemini helpers)

log = logging.getLogger("clipper")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

FONTS = ROOT / "clipping" / "fonts"
LENGTHS = {"short": (15, 35), "medium": (30, 60), "long": (45, 90)}     # seconds per clip
OPENAI_MODELS = list(dict.fromkeys(
    [m for m in [os.environ.get("OPENAI_MODEL")] if m] + ["gpt-5.4-mini", "gpt-4.1-mini"]))
SENTENCE_END = re.compile(r"[.!?۔؟…]$")


class Fail(Exception):
    """An expected problem: its message is shown to the user as it is."""


def ffmpeg(*args, cwd=None):
    p = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *map(str, args)],
                       capture_output=True, text=True, cwd=cwd)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + p.stderr.strip()[-600:])


def video_size(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
                       capture_output=True, text=True, check=True)
    w, h = p.stdout.strip().split("x")[:2]
    return int(w), int(h)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path, data):
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def input_file(d):
    found = sorted(d.glob("input.*"))
    if not found:
        raise Fail("The uploaded video is missing; upload it again.")
    return found[0]


# ---------------------------------------------------------------- analyze

def whisper_words(audio, language, model_name, progress=None):
    """[(start, end, word)] for the whole track, with Whisper's own sentence breaks kept as
    segment ends: (words, segment_end_times)."""
    log.info("Transcribing with faster-whisper %s (%s, %s)...", model_name, dub.WHISPER_COMPUTE, dub.WHISPER_DEVICE)
    model = dub.whisper_model(model_name)
    total = len(audio) / 16000
    segments, _ = model.transcribe(audio, language=language, vad_filter=True, beam_size=5, word_timestamps=True)
    words, ends = [], set()
    for s in segments:
        for w in s.words or []:
            text = w.word.strip()
            if text:
                words.append((round(w.start, 2), round(w.end, 2), text))
        if words:
            ends.add(len(words) - 1)
        if progress:
            progress(min(1.0, s.end / max(total, 1)))
    return words, ends


def sentences(words, ends, max_seconds=12.0, pause=0.8):
    """Words grouped into short units (a sentence, or up to max_seconds): the pieces a clip may
    start or end on, so a clip never starts or stops in the middle of a sentence."""
    units, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if (nxt is None or SENTENCE_END.search(w[2]) or (i in ends and nxt[0] - w[1] > 0.3)
                or nxt[0] - w[1] > pause or w[1] - cur[0][0] > max_seconds):
            units.append({"id": len(units), "start": cur[0][0], "end": cur[-1][1],
                          "text": " ".join(x[2] for x in cur), "words": [list(x) for x in cur]})
            cur = []
    return units


def cmd_analyze(args):
    d = Path(args.dir)
    src = input_file(d)
    audio_path = d / "audio.wav"
    log.info("Extracting the audio...")
    ffmpeg("-i", src, "-vn", "-ac", "1", "-ar", "16000", audio_path)
    audio = dub.load_mono(audio_path, 16000)
    model = os.environ.get("CLIP_WHISPER_MODEL") or dub.WHISPER_MODELS.get(args.language, dub.WHISPER_MODEL)

    def progress(fraction):
        (d / "progress.txt").write_text(f"{fraction:.3f}", encoding="utf-8")

    words, ends = whisper_words(audio, args.language, model, progress)
    if len(words) < 20:
        raise Fail("Hardly any speech was found in this video, so there is nothing to clip. "
                   "Check that the spoken language is right.")
    units = sentences(words, ends)
    write_json(d / "transcript.json", {"language": args.language, "duration": round(len(audio) / 16000, 2),
                                       "units": units})
    (d / "progress.txt").unlink(missing_ok=True)
    log.info("Transcribed %d words in %d sentences", len(words), len(units))


# ---------------------------------------------------------------- voices (Streamer only)

def cmd_voices(args):
    """Streamer only (gaming streams): find who speaks when on the whole video, once. The voice
    that talks the most is the streamer; sentences mostly in other voices (game characters,
    cutscenes, teammates) are "other". Never fails the job: a problem is written to voices.json."""
    d = Path(args.dir)
    t = read_json(d / "transcript.json")
    if not t:
        raise Fail("The video has not been transcribed yet.")
    audio_path = d / "audio.wav"
    if not audio_path.exists():
        ffmpeg("-i", input_file(d), "-vn", "-ac", "1", "-ar", "16000", audio_path)

    def progress(fraction):
        (d / "progress.txt").write_text(f"{fraction:.3f}", encoding="utf-8")

    try:
        turns = dub.speaker_turns(dub.load_mono(audio_path, 16000), progress=progress)
    except dub.SpeakersUnavailable as e:
        write_json(d / "voices.json", {"error": f"{e}, so the streamer cannot be told apart from game voices.",
                                       "unavailable": True})
        log.info("Streamer only: %s", e)
        return
    except Exception as e:                          # noqa: BLE001  (clips still work without it)
        log.warning("Speaker detection failed: %s", e)
        write_json(d / "voices.json", {"error": f"Speaker detection failed ({e})."})
        return
    finally:
        (d / "progress.txt").unlink(missing_ok=True)
    units = t["units"]
    talk = {}
    for u in units:
        for label, secs in dub.voice_seconds(u, turns).items():
            talk[label] = talk.get(label, 0.0) + secs
    if not talk:
        write_json(d / "voices.json", {"error": "No voices were found in the speech.", "turns": turns})
        return
    label = max(talk, key=talk.get)
    classes = dub.classify_voices(units, turns, label)
    write_json(d / "voices.json", {
        "from": "clipping", "label": label, "turns": turns,
        "talk": {k: round(v, 1) for k, v in sorted(talk.items(), key=lambda x: -x[1])},
        "classes": {str(k): v for k, v in classes.items()}})
    log.info("Streamer only: %d voice(s); the streamer is %s (%.0f%% of the talk); %d of %d sentence(s) "
             "are game or other voices", len(talk), label, 100 * talk[label] / sum(talk.values()),
             sum(v == "other" for v in classes.values()), len(units))


def streamer_on(d):
    return bool((read_json(Path(d) / "status.json") or {}).get("streamer_only"))


def game_units(d):
    """Ids of the sentences spoken by game characters or other voices, when Streamer only is on
    (empty otherwise). Unsure sentences count as the streamer's."""
    if not streamer_on(d):
        return set()
    classes = (read_json(Path(d) / "voices.json") or {}).get("classes") or {}
    return {int(k) for k, v in classes.items() if v == "other"}


# ---------------------------------------------------------------- suggest

SUGGEST_PROMPT = """You are an expert short-form video editor (YouTube Shorts, Instagram Reels, TikTok).
Below is the transcript of a {minutes:.0f}-minute video in {language}, split into numbered sentences
with their start and end times (mm:ss).

Pick the {count} best moments to post as separate short clips. A good clip:
- starts with a strong hook in its first 3 seconds (a surprising line, a question, a bold claim,
  emotion, a funny moment), never with filler like "so", "and then", "okay";
- makes sense on its own to someone who has not seen the rest of the video;
- has a clear payoff or ending (a punchline, an answer, a conclusion, an emotional peak);
- lasts between {lo} and {hi} seconds (end time of the last sentence minus start time of the first);
- does not overlap the other clips.

For each clip give:
- start_id / end_id: the numbers of its first and last sentence (end_id >= start_id);
- title: a catchy title for the post, in English, at most 8 words;
- hook: what grabs the viewer in the first seconds, in English, one sentence;
- reason: why this works as a clip, in English, one sentence;
- score: 1-10, how likely it is to do well as a short.
Best clip first.{streamer}{extra}

Transcript:
{transcript}"""


def mmss(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def ask_gemini(prompt, count):
    schema = {"type": "OBJECT", "properties": {"clips": {"type": "ARRAY", "items": {
        "type": "OBJECT", "properties": {
            "start_id": {"type": "INTEGER"}, "end_id": {"type": "INTEGER"}, "title": {"type": "STRING"},
            "hook": {"type": "STRING"}, "reason": {"type": "STRING"}, "score": {"type": "INTEGER"}},
        "required": ["start_id", "end_id", "title", "hook", "reason", "score"]}}},
        "required": ["clips"]}
    return dub.gemini_json(prompt, schema, temperature=0.4, timeout=600)["clips"]


def ask_openai(prompt, count):
    item = {"type": "object", "additionalProperties": False,
            "required": ["start_id", "end_id", "title", "hook", "reason", "score"],
            "properties": {"start_id": {"type": "integer"}, "end_id": {"type": "integer"},
                           "title": {"type": "string"}, "hook": {"type": "string"},
                           "reason": {"type": "string"}, "score": {"type": "integer"}}}
    schema = {"type": "object", "additionalProperties": False, "required": ["clips"],
              "properties": {"clips": {"type": "array", "items": item}}}
    return openai_json(prompt, schema, "clips")["clips"]


def openai_json(prompt, schema, name="answer"):
    """One ChatGPT request whose answer is JSON matching `schema` (OPENAI_MODELS in order)."""
    import urllib.error
    import urllib.request

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set in .env")
    error = None
    for model in OPENAI_MODELS:
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": name, "strict": True, "schema": schema}}}
        req = urllib.request.Request("https://api.openai.com/v1/chat/completions",
                                     data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            try:
                detail = json.loads(detail)["error"]["message"]
            except (ValueError, KeyError, TypeError):
                pass
            error = f"OpenAI error {e.code} ({model}): {detail}"
            log.warning(error)
            if e.code in (400, 404, 429, 500, 503):        # model not offered / busy: try the next
                continue
            raise RuntimeError(error) from None
        except (TimeoutError, urllib.error.URLError) as e:
            error = f"Could not reach OpenAI ({e})"
            log.warning(error)
            continue
        log.info("OpenAI answered (%s)", model)
        return json.loads(data["choices"][0]["message"]["content"])
    raise RuntimeError(error or "No OpenAI model available")


PROVIDERS = {"gemini": ("Gemini", ask_gemini, "GEMINI_API_KEY"),
             "openai": ("ChatGPT", ask_openai, "OPENAI_API_KEY")}


def fix_clips(raw, units, duration, lo, hi, count, game=frozenset()):
    """The AI's picks as real times: snapped to sentences, kept between lo and hi seconds
    (stretched or shortened by whole sentences), without overlaps. Best first."""
    out = []
    last = len(units) - 1
    for c in sorted(raw, key=lambda c: -int(c.get("score") or 0)):
        try:
            a, b = int(c["start_id"]), int(c["end_id"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= a <= last):
            continue
        b = min(max(a, b), last)
        while b < last and units[b]["end"] - units[a]["start"] < lo:          # too short: add sentences
            b += 1
        while b > a and units[b]["end"] - units[a]["start"] > hi:             # too long: drop sentences
            b -= 1
        start = max(0.0, units[a]["start"] - 0.15)
        end = min(duration, units[b]["end"] + 0.35)
        if end - start < min(lo, 8) * 0.8:
            continue
        if any(min(end, o["end"]) - max(start, o["start"]) > 0.3 * min(end - start, o["end"] - o["start"])
               for o in out):
            continue
        out.append({"start": round(start, 2), "end": round(end, 2), "first": a, "last": b,
                    "title": str(c.get("title") or "").strip()[:90],
                    "hook": str(c.get("hook") or "").strip()[:300],
                    "reason": str(c.get("reason") or "").strip()[:300],
                    "score": max(1, min(10, int(c.get("score") or 5))),
                    "text": " ".join(u["text"] for u in units[a:b + 1] if u["id"] not in game)})
        if len(out) == count:
            break
    for i, c in enumerate(out, 1):
        c["n"] = i
    return out


def cmd_suggest(args):
    d = Path(args.dir)
    t = read_json(d / "transcript.json")
    if not t:
        raise Fail("The video has not been transcribed yet.")
    units, duration = t["units"], t["duration"]
    lo, hi = LENGTHS[args.length]
    count = max(1, min(6, args.count))
    game = game_units(d)
    listing = "\n".join(f"[{u['id']}] {mmss(u['start'])}-{mmss(u['end'])} "
                        f"{'[game audio] ' if u['id'] in game else ''}{u['text']}" for u in units)
    extra = f"\nExtra instructions from the user: {args.instruction.strip()}" if args.instruction.strip() else ""
    streamer = ("\nThis is a gaming stream. Sentences marked [game audio] are spoken by game characters, "
                "cutscenes or other people, not the streamer. Build each clip around the streamer's own words "
                "and reactions (game audio may be in a clip as context), and never start a clip on [game audio]."
                if game else "")
    prompt = SUGGEST_PROMPT.format(minutes=max(1, duration / 60), language=dub.LANG_NAMES.get(t["language"], t["language"]),
                                   count=count + 2, lo=lo, hi=hi, extra=extra, streamer=streamer, transcript=listing)
    order = [args.provider] + [p for p in PROVIDERS if p != args.provider]
    errors = []
    for provider in order:
        name, ask, key = PROVIDERS[provider]
        if not os.environ.get(key):
            errors.append(f"{name}: no {key} in .env")
            continue
        log.info("Asking %s for the best clips...", name)
        try:
            raw = ask(prompt, count)
        except Exception as e:                       # noqa: BLE001  (try the other AI)
            log.warning("%s failed: %s", name, e)
            errors.append(f"{name}: {e}")
            continue
        clips = fix_clips(raw, units, duration, lo, hi, count, game)
        if clips:
            for c, roman in zip(clips, dub.roman_texts([c["text"] for c in clips], d / dub.ROMAN_SUBS)):
                c["text"] = roman                       # shown in Roman Urdu, never in Urdu script
            write_json(d / "clips.json", {"provider": provider, "length": args.length, "clips": clips})
            log.info("%s picked %d clip(s)%s", name, len(clips),
                     "" if provider == args.provider else f" (instead of {PROVIDERS[args.provider][0]})")
            return
        errors.append(f"{name}: no usable clips in its answer")
    raise Fail("Could not get clips from the AI. " + " | ".join(errors))


# ---------------------------------------------------------------- cut

def cut(src, start, end, out, preview=False):
    args = ["-ss", f"{start:.2f}", "-i", src, "-t", f"{end - start:.2f}", "-map", "0:v:0", "-map", "0:a:0?"]
    if preview:
        args += ["-vf", "scale=-2:'min(480,ih)'", "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
                 "-c:a", "aac", "-b:a", "96k"]
    else:
        args += ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-c:a", "aac", "-b:a", "192k"]
    ffmpeg(*args, "-movflags", "+faststart", out)


def cmd_cut(args):
    d = Path(args.dir)
    src = input_file(d)
    data = read_json(d / "clips.json") or {}
    for f in list(d.glob("preview_*.mp4")) + list(d.glob("thumb_*.jpg")):
        f.unlink(missing_ok=True)
    for c in data.get("clips", []):
        n, start, end = c["n"], c["start"], c["end"]
        log.info("Cutting clip %d (%s-%s)...", n, mmss(start), mmss(end))
        cut(src, start, end, d / f"preview_{n}.mp4", preview=True)
        ffmpeg("-ss", f"{start + min(1.5, (end - start) / 2):.2f}", "-i", src, "-frames:v", "1",
               "-vf", "scale=-2:'min(360,ih)'", "-q:v", "4", d / f"thumb_{n}.jpg")


def clip_info(d, n):
    data = read_json(d / "clips.json") or {}
    for c in data.get("clips", []):
        if c["n"] == n:
            return c
    raise Fail(f"There is no clip {n}.")


def full_clip(d, n):
    """clip_N.mp4 at full quality (made once)."""
    out = d / f"clip_{n}.mp4"
    c = clip_info(d, n)
    stamp = f"{c['start']:.2f}-{c['end']:.2f}"
    mark = d / f"clip_{n}.txt"
    if not out.exists() or not mark.exists() or mark.read_text(encoding="utf-8") != stamp:
        log.info("Cutting clip %d at full quality...", n)
        cut(input_file(d), c["start"], c["end"], out)
        mark.write_text(stamp, encoding="utf-8")
    return out


def cmd_full(args):
    full_clip(Path(args.dir), args.clip)


# ---------------------------------------------------------------- subtitles

STYLES = {
    # name: font (latin), font (Urdu), size factor, words per screen, uppercase
    "highlight": dict(font="Poppins", urdu="Noto Nastaliq Urdu", scale=1.0, words=3, upper=True),
    "bold": dict(font="Anton", urdu="Noto Nastaliq Urdu", scale=1.3, words=2, upper=True),
    "karaoke": dict(font="Poppins", urdu="Noto Nastaliq Urdu", scale=0.85, words=6, upper=False),
    "box": dict(font="Poppins", urdu="Noto Naskh Arabic", scale=0.8, words=7, upper=False),
}
SIZES = {"small": 0.8, "medium": 1.0, "large": 1.25}
YELLOW, GREEN, WHITE, BLACK = "&H0000E5FF", "&H0052FF7A", "&H00FFFFFF", "&H00000000"


def is_rtl(words):
    return any("\u0600" <= ch <= "\u06ff" for _, _, w in words for ch in w)


def chunks(words, size, max_chars=26, sep=" "):
    """Words split into what is on screen at once: up to `size` words, broken at pauses and
    sentence ends."""
    out, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        chars = sum(len(x[2]) + len(sep) for x in cur)
        if (nxt is None or len(cur) >= size or SENTENCE_END.search(w[2]) or w[2].endswith(",")
                or nxt[0] - w[1] > 0.6 or chars + len(nxt[2]) > max_chars):
            out.append(cur)
            cur = []
    return out


def ass_time(t):
    t = max(0.0, t)
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def ass_text(s):
    return s.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", " ")


def make_ass(words, width, height, style="highlight", size="medium", position="bottom", lang=None):
    """An .ass subtitle file: short chunks with the spoken word highlighted (or filled, for
    karaoke), sized for the video. `lang` (clipping/langs.py) picks the font and how words are
    cut; without it, Urdu script is found from the words themselves."""
    from clipping.langs import XLANGS
    spec = dict(STYLES[style])
    lspec = XLANGS.get(lang or "", {})
    rtl = lspec.get("rtl", False) if lang else is_rtl(words)
    nospace = lspec.get("nospace", False)
    if lspec.get("font"):
        font = lspec["font"]
    else:
        font = spec["urdu"] if rtl else spec["font"]
    spec["upper"] = spec["upper"] and lspec.get("upper", True)
    sep = "" if nospace else " "
    # A little letter spacing suits Latin capitals; in other scripts libass then draws each letter
    # on its own (Hindi vowel signs fall off their letters, Urdu letters stop joining).
    spacing = 1 if font in ("Poppins", "Anton") and not rtl else 0
    if nospace:                               # Chinese / Japanese: characters, not words
        spec["words"] = {"highlight": 8, "bold": 4, "karaoke": 12, "box": 14}[style]
    # Urdu fonts reserve a lot of height for Nastaliq's tall letters: bigger sizes look the same.
    script_scale = 1.6 if "Nastaliq" in font else 1.15 if rtl else 1.0
    fs = round(min(width / 11, height / 13) * spec["scale"] * SIZES[size] * script_scale)
    outline = max(2, round(fs * (0.09 if style == "bold" else 0.07)))
    shadow = max(1, round(fs * 0.04))
    align = {"bottom": 2, "middle": 5, "top": 8}[position]
    margin_v = round(height * (0.20 if height > width else 0.09)) if position != "middle" else 0
    margin_h = round(width * 0.07)
    border, out_col, back_col = 1, BLACK, "&H96000000"
    if style == "box":
        # The box is its own layer (one box per chunk); the words go on top without a border. Boxes
        # drawn with the words would split at every color change.
        outline, shadow = max(1, round(fs * 0.03)), 0
    pad = max(4, round(fs * 0.22))
    primary = GREEN if style == "karaoke" else WHITE      # karaoke: words turn green as they are said
    secondary = WHITE
    # Encoding -1: libass finds the text direction itself. With 1 (left-to-right), Urdu words after
    # a color change come out in the wrong order.
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font},{fs},{primary},{secondary},{out_col},{back_col},-1,0,0,0,100,100,{spacing},0,{border},{outline},{shadow},{align},{margin_h},{margin_h},{margin_v},{-1 if rtl else 1}
Style: Box,{font},{fs},&HFF000000,&HFF000000,&H6E000000,&H6E000000,-1,0,0,0,100,100,{0 if rtl else 1},0,3,{pad},0,{align},{margin_h},{margin_h},{margin_v},{-1 if rtl else 1}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    if nospace:
        limit = {"bold": 5, "box": 16}.get(style, 12)
    else:
        limit = 18 if style == "bold" else 26 if style != "box" else 42
    groups = chunks(words, spec["words"], max_chars=limit, sep=sep)
    for gi, g in enumerate(groups):
        start = g[0][0]
        nxt = groups[gi + 1][0][0] if gi + 1 < len(groups) else None
        end = g[-1][1] + 0.25
        if nxt is not None and nxt - g[-1][1] < 0.5:
            end = nxt                                           # no flicker between close chunks
        elif nxt is not None:
            end = min(end, nxt)
        texts = [ass_text(w[2].upper() if spec["upper"] and not rtl else w[2]) for w in g]
        if style == "karaoke":
            parts = []
            for i, w in enumerate(g):
                until = g[i + 1][0] if i + 1 < len(g) else w[1]
                parts.append(f"{{\\kf{max(1, round((until - w[0]) * 100))}}}{texts[i]}")
            lines.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Cap,,0,0,0,,{sep.join(parts)}")
            continue
        if style == "bold":
            # 1-2 big words that pop in; every third chunk in yellow.
            color = f"{{\\c{YELLOW}&}}" if gi % 3 == 2 else ""
            lines.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Cap,,0,0,0,,"
                         f"{{\\fscx118\\fscy118\\t(0,90,\\fscx100\\fscy100)}}{color}{sep.join(texts)}")
            continue
        if style == "box":
            lines.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Box,,0,0,0,,{sep.join(texts)}")
        # One event per spoken word: the whole chunk, with that word in color.
        for i, w in enumerate(g):
            a = start if i == 0 else w[0]
            b = g[i + 1][0] if i + 1 < len(g) else end
            if b - a < 0.02:
                continue
            grow = "\\fscx108\\fscy108" if style == "highlight" else ""
            text = sep.join(f"{{\\c{YELLOW}&{grow}}}{t}{{\\r}}" if j == i else t for j, t in enumerate(texts))
            lines.append(f"Dialogue: 1,{ass_time(a)},{ass_time(b)},Cap,,0,0,0,,{text}")
    return head + "\n".join(lines) + "\n"


def dub_words_en(video, d):
    """Words of an English dub as Whisper hears them, with their times."""
    wav = d / "dub_audio.wav"
    ffmpeg("-i", video, "-map", "0:a:0", "-ac", "1", "-ar", "16000", wav)
    words, _ = whisper_words(dub.load_mono(wav, 16000), "en", os.environ.get("CLIP_WHISPER_MODEL") or dub.WHISPER_MODEL)
    wav.unlink(missing_ok=True)
    return [list(w) for w in words]


def dub_words_from_lines(job_dir):
    """Words of a dub from its own subtitles (lines.csv), in Roman Urdu: each line's words spread
    over the time its dubbed take plays, by length. Used for Urdu, where Whisper's spelling drifts."""
    import soundfile as sf

    rows = dub.read_lines(job_dir)
    if not dub.shows_removed_subs(job_dir):         # removed from the dub (or game voices): no captions
        rows = [r for r in rows if not r.get("keep")]
    texts = [dub.plain(r["subtitle"]) for r in rows]
    shown = dict(zip(texts, dub.roman_texts(texts, job_dir / dub.ROMAN_SUBS)))   # Roman Urdu
    out = []
    for r in rows:
        text = shown[dub.plain(r["subtitle"])].strip()
        if not text:
            continue
        take = job_dir / "lines" / f"line_{r['id']}.wav"
        start, end = r["start"], r["end"]
        if take.exists():
            info = sf.info(str(take))
            end = start + info.frames / info.samplerate
        ws = text.split()
        total = sum(len(w) + 1 for w in ws)
        t = start
        for w in ws:
            span = (end - start) * (len(w) + 1) / total
            out.append([round(t, 2), round(t + span, 2), w])
            t += span
    return out


def roman_caption_words(d, units, offset):
    """The clip's words with their times, Urdu written in Roman Urdu: word for word when Gemini
    keeps the word count, otherwise the sentence in Roman Urdu spread over its time."""
    cache_path = d / "roman_words.json"
    cache = read_json(cache_path, {})
    todo = [u for u in units if str(u["id"]) not in cache]
    if todo:
        log.info("Writing the captions in Roman Urdu...")
        found = dub.roman_word_lists([[w[2] for w in u["words"]] for u in todo])
        for u, words in zip(todo, found):
            if words is None:
                sentence = dub.roman_texts([u["text"]], d / dub.ROMAN_SUBS)[0]
                words = sentence.split() if not dub.needs_roman(sentence) else None
            if words is not None:
                cache[str(u["id"])] = words
        write_json(cache_path, cache)
    out = []
    for u in units:
        roman = cache.get(str(u["id"]))
        if roman and len(roman) == len(u["words"]):
            out += [[w[0] - offset, w[1] - offset, rw] for w, rw in zip(u["words"], roman)]
        elif roman:                                        # spread the Roman sentence over its time
            out += spread(roman, u["start"] - offset, u["end"] - offset)
        else:                                              # no Roman (Gemini unavailable): the script
            out += [[w[0] - offset, w[1] - offset, w[2]] for w in u["words"]]
    return out


def spread(words, start, end):
    """Times for words over [start, end], by their length."""
    total = sum(len(w) + 1 for w in words) or 1
    out, t = [], start
    for w in words:
        span = (end - start) * (len(w) + 1) / total
        out.append([round(t, 2), round(t + span, 2), w])
        t += span
    return out


def cmd_render(args):
    d = Path(args.dir)
    n = args.clip
    c = clip_info(d, n)
    lang = None
    if args.audio.startswith("x"):                  # a quick dub (clipping/xdub.py)
        lang = args.audio[1:]
        video = d / f"xdub_{n}_{lang}.mp4"
        data = read_json(d / f"xdub_{n}_{lang}.json")
        if not video.exists() or not data:
            raise Fail("Dub the clip into that language first.")
        words = []
        nospace = __import__("clipping.langs", fromlist=["XLANGS"]).XLANGS[lang].get("nospace")
        for ln in data["lines"]:
            tokens = [ch for ch in ln["text"] if not ch.isspace()] if nospace else ln["text"].split()
            words += spread(tokens, ln["start"], ln["end"])
        if lang == "ur":
            lang = None                             # Roman Urdu: Latin captions
    elif args.audio == "dub":
        video = Path(args.dub_video)
        if not video.exists():
            raise Fail("The dubbed clip is not ready yet: generate the dub first.")
        log.info("Timing the subtitles to the dubbed voice...")
        words = (dub_words_en(video, d) if args.dub_lang == "en"
                 else dub_words_from_lines(Path(args.dub_dir)))
    else:
        video = full_clip(d, n)
        t = read_json(d / "transcript.json")
        game = game_units(d)
        units = [u for u in t["units"][c["first"]:c["last"] + 1] if u["id"] not in game]
        if not units and game:
            raise Fail("This clip is all game audio (Streamer only): there are no streamer words to caption.")
        words = roman_caption_words(d, units, c["start"])
    if not words:
        raise Fail("No words to put in the subtitles.")

    w, h = video_size(video)
    crop = None
    if args.shape == "face":                            # 9:16 that follows the main face
        from clipping import face
        crop = face.crop_filter(full_clip(d, n), video, d, n)   # None: the middle, as Vertical
    if args.shape in ("vertical", "face"):
        crop = crop or "crop='min(iw,ih*9/16)':ih,scale=1080:1920:flags=lanczos,setsar=1"
        w, h = 1080, 1920
    elif args.shape == "square":
        crop = "crop='min(iw,ih)':'min(iw,ih)',scale=1080:1080:flags=lanczos,setsar=1"
        w, h = 1080, 1080
    else:
        crop = "scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1"
        w, h = w - w % 2, h - h % 2
    sub = d / f"subs_{n}_{args.audio}.ass"
    sub.write_text(make_ass(words, w, h, args.style, args.size, args.position, lang=lang), encoding="utf-8")
    # Relative paths, run from the clip folder: Windows paths ("D:\...") break ffmpeg filter syntax.
    try:
        fonts = os.path.relpath(FONTS, d).replace("\\", "/")
    except ValueError:                                  # another drive: copy the fonts next to the job
        import shutil
        shutil.copytree(FONTS, d / "fonts", dirs_exist_ok=True)
        fonts = "fonts"
    out = d / f"final_{n}_{args.audio}.mp4"
    log.info("Rendering clip %d with %s subtitles (%s, %dx%d)...", n, args.style, args.shape, w, h)
    vf = f"{crop},ass={sub.name}:fontsdir={fonts}"
    if args.frame is not None:                          # tests: one picture instead of the video
        ffmpeg("-i", video, "-ss", f"{args.frame:.2f}", "-vf", vf, "-frames:v", "1",   # keeps the video's clock
               d / f"frame_{n}_{args.audio}.png", cwd=d)
        return
    ffmpeg("-i", video, "-map", "0:v:0", "-map", "0:a:0", "-vf", vf, "-c:v", "libx264", "-preset", "medium",
           "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
           out.name, cwd=d)
    log.info("Done: %s", out)


def cmd_xdub(args):
    from clipping import xdub
    xdub.run(Path(args.dir), args.clip, args.lang, args.provider)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("analyze")
    s.add_argument("--dir", required=True)
    s.add_argument("--language", default="ur")
    s.set_defaults(func=cmd_analyze)
    s = sub.add_parser("voices")
    s.add_argument("--dir", required=True)
    s.set_defaults(func=cmd_voices)
    s = sub.add_parser("suggest")
    s.add_argument("--dir", required=True)
    s.add_argument("--provider", choices=list(PROVIDERS), default="openai")
    s.add_argument("--count", type=int, default=4)
    s.add_argument("--length", choices=list(LENGTHS), default="medium")
    s.add_argument("--instruction", default="")
    s.set_defaults(func=cmd_suggest)
    s = sub.add_parser("cut")
    s.add_argument("--dir", required=True)
    s.set_defaults(func=cmd_cut)
    s = sub.add_parser("full")
    s.add_argument("--dir", required=True)
    s.add_argument("--clip", type=int, required=True)
    s.set_defaults(func=cmd_full)
    s = sub.add_parser("render")
    s.add_argument("--dir", required=True)
    s.add_argument("--clip", type=int, required=True)
    s.add_argument("--audio", default="original", help="original, dub, or x<lang> (a quick dub)")
    s.add_argument("--dub-dir", default="")
    s.add_argument("--dub-video", default="")
    s.add_argument("--dub-lang", default="en")
    s.add_argument("--style", choices=list(STYLES), default="highlight")
    s.add_argument("--shape", choices=["original", "vertical", "face", "square"], default="original")
    s.add_argument("--size", choices=list(SIZES), default="medium")
    s.add_argument("--position", choices=["bottom", "middle", "top"], default="bottom")
    s.add_argument("--frame", type=float, default=None, help="tests: save one frame (PNG) at this second")
    s.set_defaults(func=cmd_render)
    s = sub.add_parser("xdub", help="quick dub of a clip into any language in clipping/langs.py")
    s.add_argument("--dir", required=True)
    s.add_argument("--clip", type=int, required=True)
    s.add_argument("--lang", required=True)
    s.add_argument("--provider", choices=list(PROVIDERS), default="openai")
    s.set_defaults(func=cmd_xdub)
    args = p.parse_args()
    try:
        args.func(args)
    except Fail as e:
        print(str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
