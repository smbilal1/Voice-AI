"""Dub a short video clip into Hindi/Urdu with XTTS-v2, cloning every line's voice
from the original audio of that same line (so age, timbre and emotion carry over).

Stages, run in order. Each stage reads the previous stage's files from
dubbing/work/<name>/:

  prepare     cut the clip, extract audio, split vocals from music/effects (Demucs)
  transcribe  faster-whisper on the vocals -> lines.csv
  diarize     (optional) find lines where two people talk -> voices.json
  translate   draft translations into `target_text` of lines.csv
  import-subs (instead of transcribe + translate) use your own Urdu/Hindi .srt/.vtt
              (then review them and optionally fill in `speaker`)
  synth       XTTS-v2 per line, fitted to the original time slot
  check       transcribe each new line back; garbled ones fall back to the original voice
  mix         new voices + original music/effects -> dubbed video, mp3 and .srt

Example:
  python dubbing/dub.py prepare movie.mkv --name clip1 --start 00:12:30 --duration 60
  python dubbing/dub.py transcribe --name clip1
  python dubbing/dub.py translate --name clip1
  # review dubbing/work/clip1/lines.csv
  python dubbing/dub.py synth --name clip1
  python dubbing/dub.py mix --name clip1
"""

import argparse
import csv
import json
import time
import logging
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Keep every model cache on this drive (C: is nearly full).
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "torch_cache"))

import numpy as np
import soundfile as sf


def load_env(path=ROOT / ".env"):
    """Read KEY=value lines from the project's .env (without overriding real env vars)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


load_env()

WORK_DIR = Path(os.environ.get("DUB_WORK_DIR", ROOT / "dubbing" / "work"))
XTTS_DIR = Path(os.environ.get("XTTS_MODEL_DIR", ROOT / "xtts_models"))
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "large-v3-turbo")
# CPU unless the .env says otherwise. GTX 1060 (GPU studio): WHISPER_DEVICE=cuda, WHISPER_COMPUTE=int8
# (about 8x faster than the CPU; float16 is not supported there and float32 is slow).
# Colab/Kaggle: WHISPER_DEVICE=cuda, WHISPER_COMPUTE=float16.
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE = os.environ.get("WHISPER_COMPUTE", "int8")
# Checking each OmniVoice take runs next to OmniVoice on the same GPU: on a small GPU keep it on the CPU.
WHISPER_LISTEN_DEVICE = os.environ.get("WHISPER_LISTEN_DEVICE", WHISPER_DEVICE)


def whisper_model(name, device=None):
    """faster-whisper's model on WHISPER_DEVICE, or on the CPU when the GPU cannot run it
    (CUDA libraries missing, not enough GPU memory)."""
    from faster_whisper import WhisperModel

    device = device or WHISPER_DEVICE
    threads = os.cpu_count() or 4
    if device == "cuda":
        try:
            import torch  # noqa: F401  (on Windows this makes PyTorch's CUDA libraries, cuBLAS/cuDNN, findable)
            model = WhisperModel(name, device="cuda", compute_type=WHISPER_COMPUTE, cpu_threads=threads)
            model.transcribe(np.zeros(16000, np.float32), language="en")   # the libraries load only here
            return model
        except Exception as e:  # noqa: BLE001
            log.warning("Whisper cannot use the GPU (%s): using the CPU instead", str(e)[:200])
    return WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=threads)
# Speaker detection (pyannote): CPU at home (the GTX 1060 has 3 GB); Colab sets "cuda".
DIARIZE_DEVICE = os.environ.get("DIARIZE_DEVICE", "cpu")
# Transcription model per source language (the check stage keeps WHISPER_MODEL).
# Turbo is weak on Urdu. For Urdu: large-v3 fine-tuned on Urdu (kingabzpro/whisper-large-v3-urdu,
# converted to CTranslate2 int8 in whisper_models/), else plain large-v3.
URDU_WHISPER_DIR = ROOT / "whisper_models" / "whisper-large-v3-urdu-ct2"
WHISPER_MODELS = {"ur": os.environ.get("WHISPER_MODEL_UR",
                                       str(URDU_WHISPER_DIR) if (URDU_WHISPER_DIR / "model.bin").exists() else "large-v3")}
LANG_NAMES = {"en": "English", "ur": "Urdu", "hi": "Hindi"}
OMNIVOICE_MODEL = os.environ.get("OMNIVOICE_MODEL", "k2-fsa/OmniVoice")
# How far a line's length may be pushed from OmniVoice's own pace (shorter / longer).
OMNIVOICE_FASTEST, OMNIVOICE_SLOWEST = 0.75, 1.2
EXTRA_SOUND_SECONDS = 0.45   # voice before the first heard word: not the line's text (a leak)
EXTRA_SOUND_AFTER = 0.7      # after the last word (clean takes end 0.1-0.3 s after it; a breath ~0.5 s)
EXTRA_TEXT_SHARE = 1.15      # heard text this much longer than the box: words were added
LENGTHEN_NOTE = ("This line is being made LONGER, because the voice speaks it faster than the actor. "
                 "Keep the meaning and as much of the 'current' wording as you can, and add natural "
                 "spoken words (e.g. 'I love them too' -> 'I've always really loved them too'). "
                 "No new facts, no filler like 'um', no repeated words.")
PACE_FILL_SHORT = 0.92     # a take speaking for less than this share of the actor's time is redone longer
PACE_FILL_MAX = 1.35       # at most this much longer than first asked
PACE_FILL_SLOWEST = 1.45   # the longer take may be this much slower than OmniVoice's own pace (Whisper checks it)
PACE_SLOWDOWN_MAX = 1.12   # then a take still short of the actor is slowed down by up to this much
OMNIVOICE_STEPS = int(os.environ.get("OMNIVOICE_STEPS", 16))   # 32 = best quality, 16 = about 2x faster

MIX_SR = 44100
XTTS_SR = 24000
MAX_SPEEDUP = 1.3          # beyond this, time-stretched speech sounds unnatural
PROFILE_SECONDS = 6.0      # a speaker's fixed voice profile: their cleanest clips, up to this long
REF_TAIL_SECONDS = 0.3     # silence after each voice clip in the OmniVoice reference
MAX_REF_SECONDS = 12.0    # profile + the line's own clip (OmniVoice warns only above 20 s)

# Timing: the dub should take as long as the actor did, at the actor's pace.
# A line's "natural" length is its syllables at the actor's syllables-per-second;
# the voice model may speak up to FASTER x quicker or SLOWER x slower than that
# to match the actor. (frontend/src/syllables.js mirrors these numbers.)
DEFAULT_RATE = 5.0         # syllables/s when the actor's pace is unknown (typical conversational Urdu)
RATE_RANGE = (3.0, 7.5)
FASTER, SLOWER = 1.2, 1.25
# Dubbing into English: Urdu is spoken with many more (lighter) syllables per second
# than English, so copying the actor's syllables/s makes English sound rushed. Instead
# the English copies how fast the line is *for that speaker*: a line said 1.2x faster
# than the speaker's usual pace is spoken 1.2x faster than a natural English pace.
NATURAL_RATE = {"en": 4.5}   # syllables/s of relaxed spoken English (dub languages listed here use relative pace)
PACE_RANGE = (0.75, 1.3)     # how much slower/faster than natural a dubbed line may be
CSV_FIELDS = ["id", "start", "end", "speaker", "source_text", "target_text", "subtitle", "roman", "parts", "effects", "tag",
              "accent", "keep"]
# roman: the Urdu original in Roman letters, so it can be read without Urdu or Hindi script
# parts: where the actor paused inside a line, as JSON [[start, end, original text], ...]
#        (two or more parts, else empty). The dub writes the line as parts joined by " | "
#        and speaks each part at its own time, keeping the pauses.
# effects: words the actor stretched or stressed, JSON (see find_effects); the dub marks
#        the matching English word ~like this~ (stretched) or *like this* (stressed).
# tag: a sound OmniVoice makes before the line (one of SOUND_TAGS, e.g. laughter), or empty.
#        It is not part of the text, so the timing meter, the check and subtitles ignore it.

# OmniVoice's sound tags that suit English or Urdu speech.
SOUND_TAGS = ["laughter", "sigh", "dissatisfaction-hnn", "surprise-oh", "surprise-ah",
              "question-en", "question-ah", "question-oh", "confirmation-en"]
TAKE_RETRIES = 2           # extra tries when an OmniVoice take is near silent or says other words
# Clear English (--accent english): OmniVoice copies the accent of the clip it clones, and the
# actor speaks Urdu there ("be-hind", "sacrifis"). The line is said in his voice, then said
# again cloned from that English take, ENGLISH_VOICE_ROUNDS times (2 sounded clear, still him).
ENGLISH_VOICE_ROUNDS = 2
# English accents OmniVoice can be asked for (on top of clear English).
ACCENT_HINTS = ["british", "american", "australian", "canadian", "indian", "chinese", "korean",
                "japanese", "russian", "portuguese"]
# clear: clear English, no accent asked; actor: cloned straight from the actor's clip.
ACCENTS = ["clear", *ACCENT_HINTS, "actor"]
ENGLISH_VOICE_MIN_SECONDS = 2.0   # a shorter take is too little to clone from
ENGLISH_VOICE_MAX_SECONDS = 15.0  # OmniVoice wants references under ~20 s
TAKE_MATCH = 0.6           # how closely a take must say its text (heard by Whisper) to be kept at once
MIN_SPOKEN_SECONDS = 0.4  # shortest time a dubbed line (or part) gets for its words: "Yeh?" takes the
                          # actor 0.2 s, but "Him?" squeezed into that comes out as a blip
TAG_SECONDS = 0.6          # extra time a sound may take, from the free time after the line
LANG_TAGS = {"hi": "hin", "ur": "urd", "en": "eng"}   # ISO 639-2 tags for the mp4 tracks

log = logging.getLogger("dub")


def run(cmd):
    log.debug("$ %s", " ".join(map(str, cmd)))
    subprocess.run([str(c) for c in cmd], check=True)


def work_dir(name):
    d = WORK_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_mono(path, sr):
    import librosa
    audio, _ = librosa.load(str(path), sr=sr, mono=True)
    return audio


def read_lines(d):
    with open(d / "lines.csv", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["start"], r["end"] = float(r["start"]), float(r["end"])
        r["subtitle"] = r.get("subtitle") or ""
        r["roman"] = r.get("roman") or ""
        r["tag"] = (r.get("tag") or "").strip()
        r["accent"] = (r.get("accent") or "").strip()      # "" = the job's accent
        r["keep"] = "1" if (r.get("keep") or "").strip() else ""   # "1" = removed from the dub
        # None = never looked for (a job from before parts existed), [] = no pauses.
        r["parts"] = json.loads(r["parts"]) if r.get("parts") else ([] if "parts" in r else None)
        r["effects"] = json.loads(r["effects"]) if r.get("effects") else ([] if "effects" in r else None)
    return rows


def write_lines(d, rows):
    with open(d / "lines.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows([{**r, "parts": json.dumps(r["parts"], ensure_ascii=False) if r.get("parts") else "",
                      "effects": json.dumps(r["effects"], ensure_ascii=False) if r.get("effects") else ""}
                     for r in rows])


def read_json(path, default):
    import json
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path, data):
    import json
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def split_line(d, line_id, n_words):
    """Split a line after its first n_words words (of the original text, or of the
    subtitle for imported subtitles). The first part keeps the id, the second part gets
    a new one, so files keyed by the other ids stay valid. Both parts lose their audio
    and, when split by the original text, their translation. Returns the new id and
    whether the parts need translating."""
    rows = read_lines(d)
    row = next((r for r in rows if int(r["id"]) == line_id), None)
    if row is None:
        raise ValueError("Unknown line")
    field = "source_text" if row["source_text"].strip() else "subtitle"
    words = row[field].split()
    if not 0 < n_words < len(words):
        raise ValueError("Pick a split point between two words")

    timings = read_json(d / "words.json", {})
    aligned = read_json(d / ALIGNED, {})
    timed = timings.get(str(line_id))
    exact = aligned.get(str(line_id))      # forced-aligned word times: where the words really are
    if field == "source_text" and exact and len(exact) == len(words):
        first_end, second_start = exact[n_words - 1][2], exact[n_words][1]
    elif timed and len(timed) == len(words):
        first_end, second_start = timed[n_words - 1][2], timed[n_words][1]
    else:                                   # no word timings: split time by share of the text
        share = len(" ".join(words[:n_words])) / max(len(" ".join(words)), 1)
        first_end = second_start = round(row["start"] + share * (row["end"] - row["start"]), 2)
        timed = None

    new_id = max(int(r["id"]) for r in rows) + 1
    second = {**row, "id": new_id, "start": second_start, "speaker": "", field: " ".join(words[n_words:])}
    row["end"], row[field] = first_end, " ".join(words[:n_words])
    for r in (row, second):
        r["target_text"] = r["roman"] = ""
        if r.get("effects") is not None:
            r["effects"] = []         # the stretched words were found for the whole line
        if field == "source_text":
            r["subtitle"] = ""
    rows.append(second)
    rows.sort(key=lambda r: r["start"])
    if timed and len(timed) == len(words):
        timings[str(line_id)], timings[str(new_id)] = timed[:n_words], timed[n_words:]
        write_json(d / "words.json", timings)
    if exact:
        if field == "source_text" and len(exact) == len(words):
            aligned[str(line_id)], aligned[str(new_id)] = exact[:n_words], exact[n_words:]
        else:
            aligned.pop(str(line_id), None)
        write_json(d / ALIGNED, aligned)
    if row.get("parts") is not None and field == "source_text":
        find_parts(d, rows, ids=[line_id, new_id])   # the parent's pauses don't apply to the halves
    else:
        row["parts"] = second["parts"] = [] if row.get("parts") is not None else None
    write_lines(d, rows)
    for folder in ("lines", "rejected"):
        (d / folder / f"line_{line_id}.wav").unlink(missing_ok=True)
    check = read_json(d / "check.json", None)
    if check and check.pop(str(line_id), None) is not None:
        write_json(d / "check.json", check)
    return new_id, field == "source_text"


MIN_VOICE_SECONDS = 0.2    # a second voice must speak at least this long in a line to count


def line_voices(row, turns):
    """Speakers heard during a line, from the speaker-detection turns. Returns None for
    one voice, else {"count", "second_at"}: when the second voice starts in the line."""
    heard = {}
    for start, end, label in turns:
        overlap = min(end, row["end"]) - max(start, row["start"])
        if overlap > 0:
            heard.setdefault(label, []).append((max(start, row["start"]), overlap))
    talk = {label: sum(o for _, o in spans) for label, spans in heard.items()}
    voices = [label for label, secs in talk.items() if secs >= MIN_VOICE_SECONDS]
    if len(voices) < 2:
        return None
    main = max(voices, key=talk.get)
    second_at = min(s for label in voices if label != main for s, _ in heard[label])
    return {"count": len(voices), "second_at": round(second_at, 2)}


# ---------------------------------------------------------------- streamer only

# Gaming streams: only the streamer is dubbed; game characters, cutscenes and teammates keep their
# original sound. Who speaks when comes from speaker detection (voices.json); the streamer is the
# voice that talks most, unless chosen on the page. A line is the streamer's when they speak at
# least STREAMER_DUB of its voiced time; another voice's when the streamer has at most STREAMER_GAME
# and the other voice at least GAME_MIN_SECONDS; anything else is left dubbed but flagged.
STREAMER_DUB = 0.5
STREAMER_GAME = 0.2
GAME_MIN_SECONDS = 0.8


def voice_seconds(row, turns):
    """Seconds each speaker label talks inside a line."""
    talk = {}
    for start, end, label in turns:
        overlap = min(end, row["end"]) - max(start, row["start"])
        if overlap > 0:
            talk[label] = talk.get(label, 0.0) + overlap
    return talk


def speakers_summary(rows, turns):
    """Each detected voice: its talk time over the lines, and a line that is clearly theirs (to
    play as a sample). Most talk first."""
    total, best = {}, {}
    for r in rows:
        if not (r["source_text"].strip() or r["subtitle"].strip()):
            continue
        talk = voice_seconds(r, turns)
        whole = sum(talk.values())
        for label, secs in talk.items():
            total[label] = total.get(label, 0.0) + secs
            purity = secs / whole if whole else 0
            if purity >= 0.9 and secs > best.get(label, (0, None))[0]:
                best[label] = (secs, int(r["id"]))
    all_talk = sum(total.values()) or 1.0
    return [{"label": label, "seconds": round(secs, 1), "share": round(secs / all_talk, 3),
             "sample": best.get(label, (0, None))[1]}
            for label, secs in sorted(total.items(), key=lambda x: -x[1])]


def classify_voices(rows, turns, streamer):
    """id -> "streamer" | "other" | "unsure" | "unknown" (no speaker turns in the line)."""
    out = {}
    for r in rows:
        talk = voice_seconds(r, turns)
        whole = sum(talk.values())
        if whole <= 0:
            out[int(r["id"])] = "unknown"
            continue
        mine = talk.get(streamer, 0.0)
        share = mine / whole
        if share >= STREAMER_DUB:
            out[int(r["id"])] = "streamer"
        elif share <= STREAMER_GAME and whole - mine >= GAME_MIN_SECONDS:
            out[int(r["id"])] = "other"
        else:
            out[int(r["id"])] = "unsure"
    return out


# ---------------------------------------------------------------- timing

URDU_VOWEL_LETTERS = set("اآأإوؤیيىےۓئ")
URDU_SILENT = set("ھںءـ")        # aspiration mark, nasal n, lone hamza, tatweel


def _word_syllables(word):
    import re

    digits = sum(c.isdigit() for c in word)
    if digits:
        return 2.0 * digits                       # numbers are read out: ~2 syllables per digit
    if re.search(r"[a-zA-Z]", word):              # English word inside Urdu, or English text
        w = re.sub(r"[^a-z]", "", word.lower())
        n = len(re.findall(r"[aeiouy]+", w))
        if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
            n -= 1                                # silent final e: "make", "time"
        return float(max(1, n))
    if any("ऀ" <= c <= "ॿ" for c in word):
        # Devanagari: one syllable per independent vowel or consonant not killed by a virama.
        n = sum(1 for i, c in enumerate(word)
                if ("ऄ" <= c <= "औ") or ("क" <= c <= "ह" and word[i + 1:i + 2] != "्"))
        return float(max(1, n - (1 if n > 2 else 0)))   # word-final schwa is usually silent
    # Urdu script writes long vowels but not short ones; (consonants + vowel letters) / 2
    # lands within ~20% of the real count on everyday sentences.
    vowels = sum(c in URDU_VOWEL_LETTERS for c in word)
    consonants = sum(c.isalpha() and c not in URDU_VOWEL_LETTERS and c not in URDU_SILENT for c in word)
    return max(1.0, (consonants + vowels) / 2) if vowels + consonants else 0.0


def syllables(text):
    """Rough syllable count for English, Urdu or Hindi text."""
    import re
    # Split on spaces/punctuation only: \w would also split Urdu words at diacritics (zabar, zer...).
    words = re.findall(r"[^\s.,!?؟،۔:;\"'()\[\]\-–—…]+", text or "")
    # int(x + 0.5) rounds halves up, like Math.round in the frontend (round() would round 18.5 to 18).
    return int(sum(_word_syllables(w) for w in words if any(c.isalnum() for c in w)) + 0.5)


def actor_rate(row):
    """How fast the actor spoke this line, in syllables per second (pauses inside the
    line, see `parts`, don't count as speaking time)."""
    secs = speaking_seconds(row)
    n = syllables(row["source_text"])
    if n < 3 or secs < 0.5:
        return DEFAULT_RATE                       # too little to measure (or no English text)
    return min(max(n / secs, RATE_RANGE[0]), RATE_RANGE[1])


def pace_rates(rows, target):
    """Syllables per second each line should be dubbed at, by line id.

    Into English (a language in NATURAL_RATE): the natural pace of that language times
    the line's relative pace, i.e. the actor's rate on this line divided by that
    speaker's usual rate (the median over their lines, or over all lines when the speaker
    is unknown or has too few). The dub then takes as long as the actor did, fast where
    the actor was fast and slow where they were slow, without cramming syllables.
    Other dub languages keep the actor's own rate, as before."""
    if target not in NATURAL_RATE:
        return {r["id"]: actor_rate(r) for r in rows}

    def measurable(r):
        return (syllables(r["source_text"]) >= 3 and r["end"] - r["start"] >= 0.5
                and not keeps_original(r))         # lines left in the original language don't count

    def median(values):
        values = sorted(values)
        return values[len(values) // 2] if values else None

    overall = median([actor_rate(r) for r in rows if measurable(r)]) or DEFAULT_RATE
    usual = {}
    for speaker in {r["speaker"].strip() for r in rows if r["speaker"].strip()}:
        own = [actor_rate(r) for r in rows if r["speaker"].strip() == speaker and measurable(r)]
        usual[speaker] = median(own) if len(own) >= 3 else overall
    rates = {}
    for r in rows:
        pace = actor_rate(r) / usual.get(r["speaker"].strip(), overall) if measurable(r) else 1.0
        rates[r["id"]] = NATURAL_RATE[target] * min(max(pace, PACE_RANGE[0]), PACE_RANGE[1])
    return rates


def line_slots(rows):
    """Seconds each line may last: until the next line starts (minus a breath)."""
    starts = sorted(r["start"] for r in rows)
    slots = {}
    for r in rows:
        later = [s for s in starts if s > r["start"] + 0.01]
        slot = (later[0] if later else r["end"] + 1.0) - r["start"] - 0.05
        # Lines that start (almost) together would get no time at all; give them at least
        # their own length so the maths downstream never sees zero or negative time.
        slots[r["id"]] = max(slot, r["end"] - r["start"], 0.3)
    return slots


def target_seconds(row, text, slot, rate=None):
    """How long the dubbed line should be: as long as the actor took, but never
    rushing or dragging the text more than FASTER/SLOWER from its pace (`rate`, from
    pace_rates; the actor's own rate if not given). Returns (target, natural) in seconds."""
    natural = syllables(text) / (rate or actor_rate(row))
    actor = row["end"] - row["start"]
    target = min(max(actor, natural / FASTER), natural * SLOWER)
    if target > slot:
        # It would run into the next line: speak faster, but never beyond MAX_SPEEDUP
        # (past that the line overlaps the next one and the text should be shortened).
        target = max(slot, natural / MAX_SPEEDUP)
    return target, natural


def part_ranges(row, rate):
    """Syllables that fit each part of a line with pauses: [(lo, hi), ...], or [] if the
    line has no parts. Every part uses the line's pace (short parts are too few syllables
    to measure a pace of their own)."""
    import math

    ranges = []
    for start, end, _ in row.get("parts") or []:
        secs = round(end - start, 2)
        lo = max(1, math.ceil(secs * rate / SLOWER))
        ranges.append((lo, max(lo, math.floor(secs * rate * FASTER))))
    return ranges


def syllable_range(row, slot, rate=None):
    """Syllables that fit the actor's timing at the dub pace `rate` (from pace_rates; the
    actor's own rate if not given): (lo, hi, max). Below lo the line ends early, above hi
    it runs into the pause after, above max it is rushed or overlaps.
    Same formula as lineFit() in frontend/src/syllables.js."""
    import math

    secs, rate = round(speaking_seconds(row), 2), round(rate or actor_rate(row), 2)
    lo = max(1, math.ceil(secs * rate / SLOWER))
    hi = max(lo, math.floor(secs * rate * FASTER))
    return lo, hi, max(hi, math.floor(round(slot, 2) * rate * MAX_SPEEDUP))


# ---------------------------------------------------------------- fit (Gemini)

# Tried in order; the next one is used when a model is busy, over quota or unavailable
# (common on the free tier). 3.5 Flash keeps the meaning best in tests; Flash-Lite is
# almost always available and fast (~3 s per batch). Pro models have no free quota.
# Set GEMINI_MODEL in .env to put another model first.
GEMINI_MODELS = list(dict.fromkeys(
    [m for m in [os.environ.get("GEMINI_MODEL")] if m]
    + ["gemini-3.5-flash", "gemini-flash-latest", "gemini-flash-lite-latest"]))

FIT_PROMPT = """You write {target} dubbing scripts. Each line below was spoken by an actor in
{source}. The dubbed line must be spoken in the same time as the actor, so it needs a
specific number of syllables ("syllables"): "seconds" is how long the actor spoke, and the
syllable range is what a natural {target} speaker says in that time. Aim for the middle of
the range; a line far over it will sound rushed, far under it will leave the actor's mouth
moving in silence. "original" is what the actor said; "current", if given, is a draft to
improve; otherwise translate "original". "previous_line" / "next_line" are the lines around it.

Write each line in natural, everyday spoken {target}:
- Keep the meaning, tone and emotion. If the target is short, drop minor details rather than rushing.
{rules}
- Keep names. No explanations.
- A line may stop mid-sentence because the actor continues on the next line; keep that flow.
- A line with "parts" has pauses: the actor stopped between them. Write it as the same number
  of parts joined with " | " (e.g. "Yes, it's mine. | Could you move it?"), each part saying what
  its original part says, with that part's own syllable count. Every option must have all parts.
- A line with "stretched" words: the actor drew those words out (e.g. "karrrro"). In every
  option, wrap the English word that carries the same meaning or feeling in tildes, e.g.
  "Back it ~up~". Actors draw a word out to show a feeling (impatience, pleading, teasing), so
  mark the English word a native speaker would draw out for that feeling, in the same place in
  the sentence when possible: a stretched last word stays the last word ("Move it ~back~").
  A line with "stressed" words: wrap the matching English word in asterisks,
  e.g. "I *said* no". One mark per listed word, in the part where that word is.
- Count syllables as spoken: {count_examples}.
- Give 3 options per line: near the low end, the middle and the high end of its syllable range.
{instruction}{context}
Lines (JSON):
{lines}"""

FIT_RULES = {
    "ur": dict(target="Pakistani Urdu", count_examples="بالکل = bil-kul = 2, ٹھیک = 1, السلام علیکم = 6", rules="""\
- Simple words people actually say. English loanwords Pakistanis use daily are fine (e.g. انٹرن، آئیڈیا).
  Avoid Sanskrit-heavy Hindi words and stiff, formal or bookish Urdu.
- Write everything in Urdu script, English words too (یو ایس بی, not USB)."""),
    "en": dict(target="English", count_examples="beautiful = 3, I'm = 1, tomorrow = 3", rules="""\
- Conversational English as people really talk; contractions (I'm, don't, you're) are welcome.
- Carry over the feeling of Urdu forms of address (aap, ji, beta) with tone or a natural English
  word instead of keeping the Urdu word, unless it is a name."""),
}


def fit_prompt(source, target, instruction, lines, context=""):
    import json

    spec = FIT_RULES.get(target, FIT_RULES["en"])
    name = LANG_NAMES.get(source, source)
    if source == "ur":
        name = "Urdu (sometimes written in Hindi/Devanagari script)"
    extra = f"\nExtra instructions from the user: {instruction.strip()}\n" if instruction.strip() else ""
    return FIT_PROMPT.format(target=spec["target"], source=name, rules=spec["rules"],
                             count_examples=spec["count_examples"], instruction=extra, context=context,
                             lines=json.dumps(lines, ensure_ascii=False, indent=1))


def script_context(rows, title=None, limit=6000):
    """The whole video for the prompt: what it is about, who speaks, names and terms, so every
    line is written consistently. Only the lines asked for are written."""
    script = "\n".join(f"[{r['id']}] {r['speaker'] + ': ' if r['speaker'].strip() else ''}{r['source_text'].strip()}"
                       for r in rows if r["source_text"].strip())
    if len(script) > limit:
        script = script[:limit].rsplit("\n", 1)[0] + "\n[...]"
    head = f'\nThe video{f" ({title})" if title else ""}, for context only: who speaks, what the scene is about, ' \
           "names and terms. Write only the lines listed under Lines, consistently with it.\n"
    return head + script + "\n" if script else ""


def gemini_json(prompt, schema, parts=None, temperature=0.7, timeout=60, models=None, waits=None):
    """One Gemini request that returns JSON matching `schema`. `parts` (e.g. audio clips)
    go after the prompt. `models` (default GEMINI_MODELS) are tried in order, in rounds
    `waits` seconds apart (default GEMINI_BUSY_WAITS)."""
    import json
    import urllib.error
    import urllib.request

    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to D:\\Voice-AI\\.env")
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}] + (parts or [])}],
        "generationConfig": {"responseMimeType": "application/json", "responseSchema": schema,
                             "temperature": temperature},
    }
    # Short rewrites need little reasoning; low thinking makes answers several times faster.
    body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": "low"}
    error = None
    for attempt, wait in enumerate(waits or GEMINI_BUSY_WAITS):
        if attempt:
            log.warning("All Gemini models are busy: trying again in %d s", wait)
            time.sleep(wait)
        answer = _gemini_try_models(body, key, timeout, models)
        if answer is not None:
            return answer[0]
    raise RuntimeError(_gemini_last_error[0] or "No Gemini model available")


# ---------------------------------------------------------------- which AI writes the dub lines

# Video Dubbing's "AI" choice. ChatGPT (when chosen) -> Gemini -> Google Translate (the caller).
# GPT-5.5 with a little reasoning wrote the most natural, best-sized lines in tests; set
# OPENAI_DUB_MODEL in .env to put another model first.
# "openai" or "gemini": set per job by the API (DUB_AI); otherwise ChatGPT whenever its key is there.
AI_PROVIDER = os.environ.get("DUB_AI") or ("openai" if os.environ.get("OPENAI_API_KEY") else "gemini")
OPENAI_DUB_MODELS = list(dict.fromkeys(
    [m for m in [os.environ.get("OPENAI_DUB_MODEL")] if m] + ["gpt-5.5", "gpt-5.4", "gpt-4.1"]))
OPENAI_REASONING = os.environ.get("OPENAI_REASONING", "low")


def openai_json(prompt, schema, name="answer", models=None, timeout=180):
    """One ChatGPT request whose answer is JSON matching the (JSON Schema) `schema`."""
    import json
    import urllib.error
    import urllib.request

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set in .env")
    error = None
    for model in models or OPENAI_DUB_MODELS:
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": name, "strict": True, "schema": schema}}}
        if model.startswith(("gpt-5", "o")) and OPENAI_REASONING:
            body["reasoning_effort"] = OPENAI_REASONING
        req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            try:
                detail = json.loads(detail)["error"]["message"]
            except (ValueError, KeyError, TypeError):
                pass
            error = f"OpenAI error {e.code} ({model}): {detail}"
            log.warning(error)
            if e.code in (400, 404, 429, 500, 503):        # not offered / busy: try the next model
                continue
            raise RuntimeError(error) from None
        except (TimeoutError, urllib.error.URLError) as e:
            error = f"Could not reach OpenAI ({e})"
            log.warning(error)
            continue
        log.info("ChatGPT answered (%s)", model)
        return json.loads(data["choices"][0]["message"]["content"])
    raise RuntimeError(error or "No OpenAI model available")


def json_schema_of(schema):
    """A Gemini response schema as a strict JSON Schema (for ChatGPT)."""
    kind = schema["type"].lower()
    if kind == "object":
        props = {k: json_schema_of(v) for k, v in schema["properties"].items()}
        return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    if kind == "array":
        return {"type": "array", "items": json_schema_of(schema["items"])}
    return {"type": kind}


def ai_json(prompt, schema, provider=None, temperature=0.7):
    """The answer of the chosen AI (a Gemini-style `schema`): ChatGPT first when chosen, then
    Gemini. RuntimeError when neither answers (callers then use Google Translate)."""
    provider = provider or AI_PROVIDER
    errors = []
    if provider == "openai" and os.environ.get("OPENAI_API_KEY"):
        wrapped = {"type": "object", "additionalProperties": False, "required": ["answer"],
                   "properties": {"answer": json_schema_of(schema)}}
        try:
            return openai_json(prompt + '\n\nGive the answer as JSON: {"answer": ...}.', wrapped)["answer"]
        except RuntimeError as e:
            log.warning("ChatGPT failed (%s): using Gemini", e)
            errors.append(f"ChatGPT: {e}")
    if os.environ.get("GEMINI_API_KEY"):
        try:
            return gemini_json(prompt, schema, temperature=temperature)
        except RuntimeError as e:
            errors.append(f"Gemini: {e}")
    if provider != "openai" and os.environ.get("OPENAI_API_KEY"):
        # Gemini busy or out of quota: ChatGPT instead (callers then fall back to Google Translate).
        log.warning("Gemini failed: using ChatGPT")
        wrapped = {"type": "object", "additionalProperties": False, "required": ["answer"],
                   "properties": {"answer": json_schema_of(schema)}}
        try:
            return openai_json(prompt + '\n\nGive the answer as JSON: {"answer": ...}.', wrapped)["answer"]
        except RuntimeError as e:
            errors.append(f"ChatGPT: {e}")
    raise RuntimeError(" | ".join(errors) or "No AI key (GEMINI_API_KEY or OPENAI_API_KEY) in .env")


GEMINI_BUSY_WAITS = [0, 20, 60]       # seconds before each round of trying all models
_gemini_last_error = [None]


def _gemini_try_models(body, key, timeout, models=None):
    """One round over `models` (GEMINI_MODELS). (answer,) or None when all were busy or unreachable."""
    import json
    import urllib.error
    error = None
    for model in models or GEMINI_MODELS:
        try:
            try:
                data = _gemini_request(model, body, key, timeout)
            except urllib.error.HTTPError as e:
                e.body_text = e.read().decode("utf-8", errors="replace")   # the body can only be read once
                if e.code != 400 or "thinking" not in e.body_text.lower():
                    raise
                # This model does not take a thinking level: ask again without it.
                data = _gemini_request(model, {**body, "generationConfig": {
                    k: v for k, v in body["generationConfig"].items() if k != "thinkingConfig"}}, key, timeout)
        except urllib.error.HTTPError as e:
            detail = getattr(e, "body_text", None) or e.read().decode("utf-8", errors="replace")
            try:
                detail = json.loads(detail)["error"]["message"].split("\n")[0]
            except (ValueError, KeyError):
                pass
            error = f"Gemini error {e.code}: {detail}"
            if e.code in (404, 429, 500, 503):      # busy, over quota or retired: try the next model
                log.warning("%s: %s", model, error)
                continue
            raise RuntimeError(error) from None
        except (TimeoutError, urllib.error.URLError) as e:
            error = f"Could not reach Gemini ({e})"
            log.warning("%s: %s", model, error)
            continue
        parts = data["candidates"][0]["content"]["parts"]
        log.info("Gemini answered (%s)", model)
        return (json.loads("".join(p.get("text", "") for p in parts if not p.get("thought"))),)
    _gemini_last_error[0] = error
    return None


def _gemini_request(model, body, key, timeout=60):
    import json
    import urllib.request

    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fit_lines(rows, texts, instruction="", source="en", target="ur", ranges=None, provider=None, title=None):
    """Write lines with Gemini so each fits its actor's timing. `texts` maps line id
    -> current draft (empty: translate from scratch, with the whole script as context).
    Returns id -> {text, syllables, lo, hi, fits}. Gemini cannot count syllables
    reliably, so every option is counted here and the best one kept; lines with no
    fitting option get one more try with feedback. `ranges` (id -> (lo, hi)) overrides
    the syllables a line needs."""
    by_id = {str(r["id"]): r for r in rows}
    order = [str(r["id"]) for r in rows]
    slots = line_slots(rows)
    rates = pace_rates(rows, target)
    schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "id": {"type": "INTEGER"}, "options": {"type": "ARRAY", "items": {"type": "STRING"}}},
        "required": ["id", "options"]}}

    def line_range(r):
        if ranges and int(r["id"]) in ranges:
            return ranges[int(r["id"])]
        return syllable_range(r, slots[r["id"]], rates[r["id"]])[:2]

    def context(i, step):
        j = order.index(i) + step
        return by_id[order[j]]["source_text"] if 0 <= j < len(order) else ""

    results, todo, feedback = {}, [str(i) for i in texts if str(i) in by_id], {}
    for attempt in range(2):
        if not todo:
            break
        lines = []
        for i in todo:
            r = by_id[i]
            lo, hi = line_range(r)
            ranges = part_ranges(r, rates[r["id"]])
            effects = r.get("effects") or []
            item = {"id": int(i), "speaker": r["speaker"] or None, "original": r["source_text"] or None,
                    "original_roman": r.get("roman") or None,
                    "stretched": [e["word"] for e in effects if e["kind"] == "stretch"] or None,
                    "stressed": [e["word"] for e in effects if e["kind"] == "stress"] or None,
                    "parts": [{"original": t, "syllables": f"{a}-{b}"} for (_, _, t), (a, b) in
                              zip(r["parts"], ranges)] if ranges else None,
                    "current": texts.get(i) or texts.get(int(i)) or r["subtitle"],
                    "syllables": f"{lo}-{hi}", "seconds": round(speaking_seconds(r), 1),
                    "previous_line": context(i, -1) or None, "next_line": context(i, 1) or None}
            if i in feedback:
                item["note"] = feedback[i]
            lines.append({k: v for k, v in item.items() if v})
        answer = ai_json(fit_prompt(source, target, instruction, lines, script_context(rows, title)),
                         schema, provider)

        retry = []
        for item in answer:
            i = str(item.get("id"))
            if i not in by_id or i not in todo:
                continue
            r = by_id[i]
            lo, hi = line_range(r)
            mid = (lo + hi) / 2
            options = [o.strip() for o in item.get("options", []) if o and o.strip()]
            ranges = part_ranges(r, rates[r["id"]])
            if ranges:
                # Only options with one part per pause; each part scored against its own range.
                in_parts = [o for o in options if len(split_parts(o)) == len(ranges) and all(split_parts(o))]
                if in_parts:
                    def miss(o):
                        return sum(max(a - syllables(p), syllables(p) - b, 0) for p, (a, b) in zip(split_parts(o), ranges))
                    best = min(in_parts, key=lambda o: (miss(o), abs(syllables(o) - mid)))
                    best = " | ".join(split_parts(best))
                    n, fits = syllables(best), miss(best) == 0
                    score = [miss(best), abs(n - mid)]
                    if i not in results or score < results[i].get("score", [float("inf")]):
                        results[i] = {"text": best, "syllables": n, "lo": lo, "hi": hi, "fits": fits, "score": score}
                    if not fits:
                        counts = "; ".join(", ".join(str(syllables(p)) for p in split_parts(o)) for o in in_parts)
                        need = ", ".join(f"{a}-{b}" for a, b in ranges)
                        feedback[i] = f"Your last options had {counts} syllables per part; the parts need {need}."
                        retry.append(i)
                    continue
                feedback[i] = f"Write exactly {len(ranges)} parts joined with ' | '."
                retry.append(i)
                options = [plain(o) for o in options]    # fall back: the line is spoken in one piece
            if not options:
                continue
            # In range and closest to the middle wins; otherwise the one nearest the range.
            best = min(options, key=lambda o: (max(lo - syllables(o), syllables(o) - hi, 0), abs(syllables(o) - mid)))
            n = syllables(best)
            # (A line already written in parts keeps that over a single-piece fallback.)
            if i not in results or ("|" not in results[i]["text"]
                                    and abs(n - mid) < abs(results[i]["syllables"] - mid)):
                results[i] = {"text": best, "syllables": n, "lo": lo, "hi": hi, "fits": lo <= n <= hi}
            if not results[i]["fits"] and i not in retry:
                counts = ", ".join(str(syllables(o)) for o in options)
                feedback[i] = f"Your last options had {counts} syllables; it needs {lo}-{hi}."
                retry.append(i)
        todo = retry
    return {int(i): v for i, v in results.items()}


# ---------------------------------------------------------------- adapt (whole-scene translation)

# Line by line, a sentence the actor split over several lines comes out word for word (Urdu
# puts the verb last, so half a sentence cannot be translated on its own). So the dub is
# written like a scriptwriter would: pass 1 reads the whole clip and writes each sentence in
# natural speech, with no syllable counts in the way; pass 2 cuts each sentence back into its
# lines, each sized to the actor's time.

SENTENCE_END = (".", "?", "!", "۔", "؟", "…")
GROUP_MAX_LINES = 4
GROUP_MAX_SECONDS = 15.0
GROUP_MAX_GAP = 1.0

ADAPT_PROMPT = """You are a professional {target} dubbing scriptwriter adapting a {source} video.
First read the whole script below and understand the scene: who is speaking, what they mean,
the tone (a YouTuber is casual and excited, a drama is not), jokes and emotion.

Then write each numbered sentence the way a native {target} writer would have written it for
this scene in the first place: natural, everyday spoken {target}. Do NOT translate word for word.
Rephrase freely, change the sentence order, and use the expressions people really say, as long
as the meaning, intent and feeling stay the same. Translate idioms by their meaning.
{rules}
- Keep names. Each sentence should take about as long to say as the original ("seconds").
{example}{instruction}{context}
Sentences to write (JSON):
{groups}"""

ADAPT_EXAMPLES = {
    "ur": """
Example of what NOT to do and what to do (shown in Roman Urdu; you write Urdu script):
  Original: "I just started this 10-minute timer, and when it hits zero, that room all the way
  over there, full of money, will explode."
  Word for word (bad): "Main ne abhi yeh 10 minute ka timer shuru kiya, aur jab yeh zero ho, woh
  kamra wahan, paison se bhara, phat jaye ga."
  Natural (good): "Maine abhi 10 minute ka timer laga diya hai. Jaise hi yeh zero hua, woh
  saamne wala paison se bhara kamra udd jaye ga!"
""",
    "en": """
Example of what NOT to do and what to do:
  Original (Urdu): "Aap ne to kamaal kar diya, main to soch bhi nahi sakta tha."
  Word for word (bad): "You have done wonder, I could not even think."
  Natural (good): "You actually pulled it off. I never would've imagined that."
""",
}

SPLIT_PROMPT = """You are fitting a {target} dub to an actor's timing. Each group below is ONE
sentence, already written in natural {target} ("sentence"). The actor said it over several lines,
one after another; cut the sentence into those lines, in time order.
- A line's piece does NOT have to match what that line said in {source}: {target} word order
  differs (e.g. the verb comes last in Urdu). Only the whole group has to say the sentence.
- Cut only where a speaker would naturally pause, never inside a word or a set phrase.
- Each line is spoken in its own time: "syllables" is the range for that line ("seconds" is how
  long the actor spoke it). Aim for the middle. Adjust the wording a little if a piece is far too
  long or short, but keep the sentence natural: that matters more than an exact count.
- A line with "parts" had pauses inside it: write its piece as that many parts joined with " | ".
- A line with "stretched" words: wrap the {target} word that carries that feeling in tildes
  (e.g. "Back it ~up~"); "stressed" words: in asterisks (e.g. "I *said* no").
{rules}
- Count syllables as spoken: {count_examples}.
- Give 2 versions of each group (different cuts or wording). Each version lists the text of every
  line of the group, in order (exactly as many texts as the group has lines).
Groups (JSON):
{groups}"""


def sentence_groups(rows, ids):
    """The lines to write (ids), grouped into the sentences they belong to: a group ends at
    sentence punctuation, a new speaker, a gap over GROUP_MAX_GAP, or GROUP_MAX_LINES /
    GROUP_MAX_SECONDS. Lines not being written break groups."""
    want = {int(i) for i in ids}
    groups, cur = [], []
    for r in rows:
        if int(r["id"]) not in want:
            if cur:
                groups.append(cur)
            cur = []
            continue
        if cur:
            prev = cur[-1]
            ended = prev["source_text"].strip().endswith(SENTENCE_END)
            if (ended or prev["speaker"].strip() != r["speaker"].strip() or r["start"] - prev["end"] > GROUP_MAX_GAP
                    or len(cur) >= GROUP_MAX_LINES or r["end"] - cur[0]["start"] > GROUP_MAX_SECONDS):
                groups.append(cur)
                cur = []
        cur.append(r)
    if cur:
        groups.append(cur)
    return groups


def adapt_lines(rows, ids, source="en", target="ur", provider=None, title=None, instruction=""):
    """Write lines `ids` from scratch, the whole scene at once (see above). Returns
    id -> {text, syllables, lo, hi, fits}, like fit_lines. RuntimeError if no AI answers."""
    import json
    spec = FIT_RULES.get(target, FIT_RULES["en"])
    src_name = "Urdu" if source == "ur" else LANG_NAMES.get(source, source)
    slots = line_slots(rows)
    rates = pace_rates(rows, target)
    context = script_context(rows, title)
    extra = f"\nExtra instructions from the user: {instruction.strip()}\n" if instruction.strip() else ""
    groups = [g for g in sentence_groups(rows, ids) if any(r["source_text"].strip() for r in g)]

    def rng(r):
        return syllable_range(r, slots[r["id"]], rates[r["id"]])[:2]

    def pieces(r):
        ranges = part_ranges(r, rates[r["id"]])
        return [{"original": t, "syllables": f"{a}-{b}"} for (_, _, t), (a, b) in zip(r["parts"], ranges)] \
            if ranges else None

    results, best_over = {}, {}
    batch, size = [], 0
    batches = []
    for g in groups:                                  # about 20 lines per request
        if batch and size + len(g) > 20:
            batches.append(batch)
            batch, size = [], 0
        batch.append(g)
        size += len(g)
    if batch:
        batches.append(batch)

    for gs in batches:
        # Pass 1: natural sentences, the whole scene in view.
        gs = {int(g[0]["id"]): g for g in gs}           # a sentence = the id of its first line
        ask = [{"sentence": k, "speaker": g[0]["speaker"] or None,
                "original": " ".join(r["source_text"].strip() for r in g),
                "original_roman": " ".join(r.get("roman") or "" for r in g).strip() or None,
                "seconds": round(sum(speaking_seconds(r) for r in g), 1)} for k, g in gs.items()]
        schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
            "sentence": {"type": "INTEGER"}, "text": {"type": "STRING"}}, "required": ["sentence", "text"]}}
        answer = ai_json(ADAPT_PROMPT.format(
            target=spec["target"], source=src_name, rules=spec["rules"], example=ADAPT_EXAMPLES.get(target, ""),
            instruction=extra, context=context,
            groups=json.dumps([{k: v for k, v in a.items() if v is not None} for a in ask], ensure_ascii=False, indent=1)),
            schema, provider, temperature=0.8)
        written = {int(a["sentence"]): (a.get("text") or "").strip() for a in answer
                   if (a.get("text") or "").strip() and int(a.get("sentence", -1)) in gs}

        # Pass 2: each sentence cut into its lines, sized to the actor's time.
        todo = {k: g for k, g in gs.items() if k in written}
        feedback = {}
        for attempt in range(2):
            if not todo:
                break
            ask = []
            for k, g in todo.items():
                lines = []
                for r in g:
                    lo, hi = rng(r)
                    effects = r.get("effects") or []
                    item = {"id": int(r["id"]), "original": r["source_text"].strip() or None,
                            "syllables": f"{lo}-{hi}", "seconds": round(speaking_seconds(r), 1), "parts": pieces(r),
                            "stretched": [e["word"] for e in effects if e["kind"] == "stretch"] or None,
                            "stressed": [e["word"] for e in effects if e["kind"] == "stress"] or None}
                    lines.append({a: b for a, b in item.items() if b})
                group = {"group": k, "sentence": written[k], "lines": lines}
                if k in feedback:
                    group["note"] = feedback[k]
                ask.append(group)
            schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
                "group": {"type": "INTEGER"},
                "versions": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
                    "lines": {"type": "ARRAY", "items": {"type": "STRING"}}}, "required": ["lines"]}}},
                "required": ["group", "versions"]}}
            answer = ai_json(SPLIT_PROMPT.format(target=spec["target"], source=src_name, rules=spec["rules"],
                                                 count_examples=spec["count_examples"],
                                                 groups=json.dumps(ask, ensure_ascii=False, indent=1)),
                             schema, provider, temperature=0.5)
            retry = {}
            for item in answer:
                k = int(item.get("group", -1))
                g = todo.get(k)
                if g is None:
                    continue
                spans = [rng(r) for r in g]
                total_lo, total_hi = sum(a for a, _ in spans), sum(b for _, b in spans)
                mid = (total_lo + total_hi) / 2
                best = None
                for v in item.get("versions") or []:
                    texts = [t.strip() for t in v.get("lines") or []]
                    if len(texts) != len(g) or not all(texts):
                        continue
                    clean = []
                    for r, t in zip(g, texts):
                        want = len(part_ranges(r, rates[r["id"]]) or [])
                        parts = split_parts(t)
                        # Wrong number of pieces: kept in one piece for now (normalize_parts cuts
                        # it at the actor's pauses); the ~word~ marks stay either way.
                        clean.append(" | ".join(parts) if want and len(parts) == want
                                     else " ".join(p for p in parts if p))
                    counts = [syllables(plain(t)) for t in clean]
                    n = sum(counts)
                    # The group's length decides (Urdu-script counts are rough): within ~15% of
                    # the range the first, most natural version is kept.
                    over = max(total_lo - n, n - total_hi, 0) / max(mid, 1)
                    # ...and no single line far outside its own time (it would run into the next).
                    worst = max(max(a - c, c - b, 0) / max(b, 1) for c, (a, b) in zip(counts, spans))
                    lines_miss = sum(max(a - c, c - b, 0) for c, (a, b) in zip(counts, spans))
                    bad = over > 0.15 or worst > 0.3
                    key = (bad, lines_miss if bad else 0)
                    over = max(over, worst - 0.15) if worst > 0.3 else over
                    if best is None or key < best[0]:
                        best = (key, clean, counts, over)
                if best is None:
                    feedback[k] = f"Give exactly {len(g)} texts per version, one per line."
                    retry[k] = g
                    continue
                _, clean, counts, over = best
                key = k
                if key in best_over and over >= best_over[key]:
                    continue                      # the first try fitted better: keep it
                best_over[key] = over
                for r, t, c, (a, b) in zip(g, clean, counts, spans):
                    results[int(r["id"])] = {"text": t, "syllables": c, "lo": a, "hi": b, "fits": a <= c <= b}
                if over > 0.15 and attempt == 0:
                    feedback[k] = (f"Your lines had {', '.join(map(str, counts))} syllables; they need "
                                   f"{', '.join(f'{a}-{b}' for a, b in spans)}. Keep it natural, but adjust the length.")
                    retry[k] = g
            todo = retry
    log.info("Adapted %d line(s) in %d sentence(s)", len(results), len(groups))
    return results


# ---------------------------------------------------------------- prepare

def has_video(path):
    """True if the file has a real picture (not just an MP3's embedded cover art)."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v",
                            "-show_entries", "stream=codec_name:stream_disposition=attached_pic",
                            "-of", "json", str(path)], capture_output=True, text=True)
    try:
        streams = json.loads(probe.stdout or "{}").get("streams", [])
    except ValueError:
        return False
    return any(not s.get("disposition", {}).get("attached_pic") for s in streams)


def cmd_prepare(args):
    d = work_dir(args.name)
    clip = d / "clip.mp4"
    cut = ["-ss", args.start] if args.start else []
    dur = ["-t", str(args.duration)] if args.duration else []
    if has_video(args.input):
        # Re-encode instead of stream copy so the cut lands exactly on the requested time.
        run(["ffmpeg", "-y", "-loglevel", "error", *cut, "-i", args.input, *dur,
             "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-c:a", "aac", "-b:a", "192k", clip])
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", clip, "-vn", "-ac", "2", "-ar", MIX_SR, d / "audio.wav"])
    else:
        # Audio only (MP3, a WhatsApp .ogg voice note...): no clip.mp4, so mix writes audio files only.
        clip.unlink(missing_ok=True)
        run(["ffmpeg", "-y", "-loglevel", "error", *cut, "-i", args.input, *dur,
             "-vn", "-ac", "2", "-ar", MIX_SR, d / "audio.wav"])
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", d / "audio.wav", "-b:a", "192k", d / "original.mp3"])

    import torch
    on_gpu = torch.cuda.is_available()
    log.info("Separating vocals from music/effects (Demucs htdemucs, %s)...", "GPU" if on_gpu else "CPU")
    demucs = [sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs",
              "-o", d / "separated", d / "audio.wav"]
    try:
        run(demucs + (["-d", "cuda"] if on_gpu else ["-d", "cpu"]))
    except Exception as e:
        if not on_gpu:
            raise
        # A small graphics card can run out of memory on a long video: do it on the CPU.
        log.warning("Demucs on the GPU failed (%r): separating on the CPU instead", e)
        run(demucs + ["-d", "cpu"])
    stems = d / "separated" / "htdemucs" / "audio"
    os.replace(stems / "vocals.wav", d / "vocals.wav")
    os.replace(stems / "no_vocals.wav", d / "background.wav")
    loud_vocals(d)
    log.info("Prepared %s", d)


SPEECH_DB = -20.0          # loudness quiet speech is raised to before voice cloning


def louder(audio, target_db=SPEECH_DB, peak=0.97):
    """Raise (never lower) speech to target_db, measured on its voiced parts only so
    long silences don't count; capped so the loudest peak stays below `peak`."""
    if not len(audio):
        return audio
    frame = 2048
    n = len(audio) // frame
    frames = audio[: n * frame].reshape(n, frame) if n else audio[None, :]
    levels = np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9
    voiced = levels[levels > levels.max() * 0.1]          # within 20 dB of the loudest frame
    speech = float(np.sqrt(np.mean(voiced ** 2)))
    top = float(np.abs(audio).max()) + 1e-9
    gain = min(10 ** (target_db / 20) / speech, peak / top)
    return (audio * max(gain, 1.0)).astype(np.float32)


def loud_vocals(d):
    """vocals_loud.wav: the vocals raised to normal speech level, for speaker detection
    and voice references. vocals.wav stays as it is, for transcription and the final mix."""
    out = d / "vocals_loud.wav"
    if not out.exists():
        audio, sr = sf.read(d / "vocals.wav", dtype="float32")
        mono = audio.mean(axis=1) if audio.ndim > 1 else audio
        sf.write(out, louder(mono), sr)
    return out


# ---------------------------------------------------------------- transcribe

def split_on_pauses(segments, max_gap):
    """One line per Whisper segment, additionally cut at sentence ends and at pauses
    longer than max_gap, so each line has tight timing and (usually) one speaker.
    Fast dialogue can come back without punctuation, so segment ends always cut."""
    for seg in segments:
        current = []
        for w in seg.words or []:
            if current and w.start - current[-1].end > max_gap:
                yield current
                current = []
            current.append(w)
            if w.word.strip()[-1:] in ".?!":
                yield current
                current = []
        if current:
            yield current


MAX_HUMAN_RATE = 14.0      # syllables per second (counts run high for English written in Urdu script); real
                           # speech stays far below, Whisper hallucinations far above (e.g. 24 syllables in 0.14 s)


def is_hallucination(text, seconds):
    """Whisper sometimes 'hears' words in music or silence, typically a full sentence
    squeezed into a fraction of a second. Nobody speaks that fast."""
    return syllables(text) > 2 and syllables(text) / max(seconds, 0.05) > MAX_HUMAN_RATE


HEAR_PROMPT = """You are correcting the Urdu transcript of a video, line by line. After this
message comes one audio clip per line, each preceded by its line id and the text a speech
recogniser (Whisper) heard. Whisper often gets names, places and the English words people
mix into Urdu wrong (it wrote "question turns" for "twists and turns", "lurk" for "Ladakh").
It also tends to TRANSLATE English phrases into Urdu: for a speaker who said "so pretty" it
wrote "بہت خوبصورت ہے", for "and it's so pretty" it wrote "اور یہ بہت خوبصورت ہے". Whisper's
text is only a hint for where the line is; trust what you hear over it.

For each line, listen and write exactly what is said, word for word:
- "urdu": Urdu script for the Urdu words; every word or phrase the speaker says in English
  stays English, in Latin letters ("so pretty", "trees", "hydrated"). Never Hindi (Devanagari)
  script. Write names and places correctly.
- "roman": the same in Roman Urdu, as Pakistanis text (e.g. "Yeh gaari aapki hai?").
Do not translate, summarise, tidy up or drop words; keep repetitions and fillers.
If a clip has no clear speech (music, noise), return Whisper's text unchanged.
"singing": true only if the clip is just singing (a song, lyrics) with nobody speaking.
If anyone speaks in the clip (talking, laughing, shouting), even over a song playing behind,
it is false: that line is dubbed. When unsure, false.

The whole script as Whisper heard it, for names and topic (it has the same mistakes):
{script}"""
HEAR_BATCH_SECONDS = 90       # audio per Gemini request
# Listening needs a full model: the lite one, used when the others are busy, mostly hands
# Whisper's text back unchanged (on Kaggle it "heard" 30 of 67 lines exactly as Whisper wrote
# them, English turned into Urdu and all). So the full models are waited for first; lite is
# the last resort.
HEAR_MODELS = [m for m in GEMINI_MODELS if "lite" not in m]
HEAR_LITE_MODELS = [m for m in GEMINI_MODELS if "lite" in m]
HEAR_BUSY_WAITS = [0, 30, 60, 120]

# ChatGPT listens with its audio models (Chat Completions with audio input). They do not take
# a JSON schema, so the answer's JSON is read from the text. Shown Whisper's text for each
# line, gpt-audio-1.5 mostly copied it, mistakes and all ("pura ghada koon" for "bura bhala
# kahun"); given only the audio it heard the line right. So it gets no Whisper text at all: given
# the whole script "for names only", it copied that too, Whisper's nonsense words included. And it
# hears one line per request: with several clips in one request its answers slid onto the wrong
# lines (line 2 got the end of line 1, line 3 got line 2...).
OPENAI_HEAR_MODELS = list(dict.fromkeys(
    [m for m in [os.environ.get("OPENAI_HEAR_MODEL")] if m] + ["gpt-audio-1.5", "gpt-audio", "gpt-4o-audio-preview"]))
OPENAI_HEAR_WORKERS = 6
OPENAI_HEAR_PROMPT = """You are writing the exact transcript of one line of an Urdu video (a Pakistani
drama, vlog or show). After this message comes the line's audio clip. People mix English words
and phrases into their Urdu ("I hate you", "feel free", "hurt karun").

Listen and write exactly what is said in the clip, word for word, in spoken order:
"words": one entry per spoken word, each with
- "urdu": the word in Urdu script; a word said in English stays English, in Latin letters
  ("hate", "free"). Never Hindi (Devanagari) script.
- "roman": the same word in Roman Urdu as Pakistanis text it ("kabhi", "chahta", "hai");
  an English word as it is spelled in English.
Do not translate, summarise, tidy up or drop words; keep repetitions, fillers and
stammers. Add the punctuation the speaker's voice gives (comma, full stop, question mark) to
the end of the "urdu" word it follows ("کروں،", "ہے۔", "you,").
Write only what you hear in this clip: nothing from before or after it, nothing guessed.
If the clip has no clear speech (music, noise), give "words": [].
"singing": true only if the clip is just singing (a song, lyrics) with nobody speaking. If
anyone speaks in the clip, even over a song playing behind, it is false. When unsure, false.

Answer with JSON only, no other text:
{"words": [{"urdu": "...", "roman": "..."}], "singing": false}"""


def _hear_batches(rows, seconds):
    batches, batch, secs = [], [], 0.0
    for r in rows:
        length = float(r["end"]) - float(r["start"]) + 0.3
        if batch and secs + length > seconds:
            batches.append(batch); batch, secs = [], 0.0
        batch.append(r); secs += length
    if batch:
        batches.append(batch)
    return batches


def _clip_wav(audio, sr, r):
    """A line's audio (with 0.15 s either side) as WAV bytes."""
    import io
    a = int(max(0.0, float(r["start"]) - 0.15) * sr)
    b = int((float(r["end"]) + 0.15) * sr)
    buf = io.BytesIO()
    sf.write(buf, audio[a:b], sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _json_in(text):
    """The JSON object in a model's text answer (it may wrap it in ``` fences)."""
    import json
    import re
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except ValueError:
        a, b = text.find("{"), text.rfind("}")
        return json.loads(text[a:b + 1])


def _latin_marks(word):
    """An English word ends with English punctuation ("you۔" -> "you."): an Urdu full stop on
    English text would make the line look Urdu (in_language)."""
    if word[:1].isascii() and word[:1].isalpha():
        return word.translate(str.maketrans({"۔": ".", "،": ",", "؟": "?", "؛": ";"}))
    return word


def openai_hear(batch, audio, sr, script=None, timeout=240):
    """ChatGPT listens to a batch of lines, one request per line (in parallel):
    [{id, urdu, roman, singing, pairs}], pairs being [(urdu word, roman word), ...] in spoken
    order (used to time each word). `script` is not used (see OPENAI_HEAR_MODELS). RuntimeError
    when no audio model answers any line."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(OPENAI_HEAR_WORKERS) as pool:
        results = list(pool.map(lambda r: _openai_hear_one(r, audio, sr, timeout), batch))
    out = [x for x in results if not isinstance(x, RuntimeError)]
    if not out and results:
        raise results[0]
    if len(out) < len(results):
        log.warning("ChatGPT could not listen to %d of %d lines", len(results) - len(out), len(results))
    log.info("ChatGPT listened to lines %s-%s", batch[0]["id"], batch[-1]["id"])
    return out


def _openai_hear_one(r, audio, sr, timeout):
    """One line heard by ChatGPT ({id, urdu, roman, singing, pairs}), or the RuntimeError."""
    import base64
    import json
    import urllib.error
    import urllib.request

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set in .env")
    content = [{"type": "text", "text": OPENAI_HEAR_PROMPT},
               {"type": "input_audio", "input_audio": {
                   "data": base64.b64encode(_clip_wav(audio, sr, r)).decode(), "format": "wav"}}]
    error = None
    for model in OPENAI_HEAR_MODELS:
        body = {"model": model, "modalities": ["text"], "temperature": 0,
                "messages": [{"role": "user", "content": content}]}
        req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            answer = _json_in(data["choices"][0]["message"]["content"] or "")
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            try:
                detail = json.loads(detail)["error"]["message"]
            except (ValueError, KeyError, TypeError):
                pass
            error = f"OpenAI error {e.code} ({model}): {detail}"
            log.warning(error)
            if e.code in (400, 404, 429, 500, 502, 503):
                continue
            return RuntimeError(error)
        except (TimeoutError, urllib.error.URLError, ValueError, KeyError, IndexError, AttributeError) as e:
            error = f"{model}: {e!r}"
            log.warning("ChatGPT could not listen to line %s (%s)", r["id"], error)
            continue
        if not isinstance(answer, dict):
            error = f"{model}: answer was not a JSON object"
            continue
        if isinstance(answer.get("lines"), list):      # answered in the old many-lines shape
            answer = (answer["lines"] or [{}])[0]
        pairs = [((w.get("urdu") or "").strip(), (w.get("roman") or "").strip())
                 for w in answer.get("words") or [] if isinstance(w, dict)]
        pairs = [(_latin_marks(u), ro or u) for u, ro in pairs if u]
        return {"id": r["id"], "singing": bool(answer.get("singing")), "pairs": pairs,
                "urdu": " ".join(u for u, _ in pairs), "roman": " ".join(ro for _, ro in pairs)}
    return RuntimeError(error or "No OpenAI audio model available")


def gemini_hear(batch, audio, sr, script):
    """Gemini listens to a batch of lines: [{id, urdu, roman, singing}]. The full models are
    waited for; the lite one is the last resort. RuntimeError when none answers."""
    import base64
    schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "id": {"type": "INTEGER"}, "urdu": {"type": "STRING"}, "roman": {"type": "STRING"},
        "singing": {"type": "BOOLEAN"}}, "required": ["id", "urdu", "roman", "singing"]}}
    parts = []
    for r in batch:
        parts.append({"text": f'Line {r["id"]} (Whisper heard: {r["source_text"]}):'})
        parts.append({"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(_clip_wav(audio, sr, r)).decode()}})
    prompt = HEAR_PROMPT.format(script=script)
    try:
        return gemini_json(prompt, schema, parts=parts, temperature=0.0, timeout=180,
                           models=HEAR_MODELS or None, waits=HEAR_BUSY_WAITS)
    except RuntimeError as e:
        if not HEAR_LITE_MODELS:
            raise
        log.warning("The full Gemini models are busy (%s): lines %s-%s are checked by the lite "
                    "model, which often misses English said inside Urdu", e, batch[0]["id"], batch[-1]["id"])
        return gemini_json(prompt, schema, parts=parts, temperature=0.0, timeout=180,
                           models=HEAR_LITE_MODELS, waits=[0])


def hear_lines(d, rows, songs_only=False, provider=None):
    """The AI listens to each line's audio and corrects Whisper's Urdu (names, places, English
    words inside Urdu, misheard words) and marks sung lines (r["_song"]). ChatGPT first when it
    is the chosen AI (it also gives each word's Roman Urdu: r["_pairs"], used to time the words),
    else Gemini; the other one when the first fails. Whisper's timings are kept. A correction
    far longer or shorter than what Whisper heard is not used.
    Returns id -> {whisper, heard, by}, for heard.json."""
    provider = provider or AI_PROVIDER
    order = ["openai", "gemini"] if provider == "openai" else ["gemini", "openai"]
    order = [p for p in order if os.environ.get("OPENAI_API_KEY" if p == "openai" else "GEMINI_API_KEY")]
    if not rows or not order:
        return {}
    sr = 16000
    audio = load_mono(d / "vocals.wav", sr)
    script = "\n".join(f'{r["id"]}: {r["source_text"]}' for r in rows)
    by_id = {str(r["id"]): r for r in rows}

    def listen(batch, providers):
        for who in providers:
            try:
                if who == "openai":
                    return who, openai_hear(batch, audio, sr, script)
                return who, gemini_hear(batch, audio, sr, script)
            except RuntimeError as e:
                log.warning("%s could not listen to lines %s-%s (%s)", "ChatGPT" if who == "openai" else "Gemini",
                            batch[0]["id"], batch[-1]["id"], e)
        return None, []

    from concurrent.futures import ThreadPoolExecutor
    # ChatGPT: each line is its own request inside openai_hear (in parallel), so a batch is only
    # a group of lines; Gemini hears a batch's lines in one request.
    batches = _hear_batches(rows, 300 if order[0] == "openai" else HEAR_BATCH_SECONDS)
    with ThreadPoolExecutor(max_workers=1) as pool:
        answers = list(pool.map(lambda b: listen(b, order), batches))
    record, changed = {}, 0
    for batch, (who, answer) in zip(batches, answers):
        if who is None:
            log.warning("Lines %s-%s keep Whisper's text", batch[0]["id"], batch[-1]["id"])
            continue
        name = "ChatGPT" if who == "openai" else "Gemini"
        for item in answer:
            r = by_id.get(str(item.get("id")))
            urdu, roman = (item.get("urdu") or "").strip(), (item.get("roman") or "").strip()
            if r is None or r not in batch:
                continue
            if item.get("singing"):
                r["_song"] = True
                record[str(r["id"])] = {"whisper": r["source_text"], "heard": urdu, "by": who, "singing": True}
                log.info("line %s is singing (%s): not dubbed", r["id"], urdu or r["source_text"])
                continue
            if not urdu:
                continue
            old = r["source_text"]
            if is_devanagari(urdu) and not is_devanagari(old):
                log.info("line %s: %s wrote %r in Hindi script: kept Whisper's %r", r["id"], name, urdu, old)
                continue
            n_old, n_new = syllables(old), syllables(urdu)
            # A correction fixes words; it does not add or drop half the line. English heard where
            # Whisper wrote Urdu is shorter: Whisper had translated it ("I hate you" -> "آپ کو ہیٹ کرتا ہوں").
            low = 0.45 if any(c.isascii() and c.isalpha() for c in urdu) else 0.6
            if n_old >= 4 and not low <= n_new / n_old <= 1.6:
                log.info("line %s: %s heard %r, too different from Whisper's %r: kept Whisper's", r["id"], name, urdu, old)
                continue
            if songs_only:
                record[str(r["id"])] = {"whisper": old, "heard": urdu, "by": who, "checked": "song"}
                continue
            record[str(r["id"])] = {"whisper": old, "heard": urdu, "by": who}
            if urdu != old:
                changed += 1
                log.info("line %s: %s  ->  %s", r["id"], old, urdu)
            r["source_text"], r["roman"] = urdu, roman
            if item.get("pairs"):
                r["_pairs"] = item["pairs"]
    log.info("The AI listened to %d lines and corrected %d", len(record), changed)
    return record


GAP_MIN_SECONDS = 0.8      # speech this long with no line on it is transcribed again


def missed_speech(model, d, rows, language, collect):
    """Lines for speech that Whisper skipped: voice found by the voice detector where no
    line is, transcribed again on its own (Whisper does well on a short clip)."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    sr = 16000
    audio = load_mono(d / "vocals.wav", sr)
    speech = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=500, speech_pad_ms=100))
    covered = sorted((r["start"] - 0.3, r["end"] + 0.3) for r in rows)

    def minus(piece, cover):
        if cover[1] <= piece[0] or cover[0] >= piece[1]:
            return [piece]
        return [p for p in ((piece[0], cover[0]), (cover[1], piece[1])) if p[1] - p[0] > 0.05]

    gaps = []
    for sp in speech:
        pieces = [(sp["start"] / sr, sp["end"] / sr)]
        for cover in covered:
            pieces = [p for piece in pieces for p in minus(piece, cover)]
        gaps += [p for p in pieces if p[1] - p[0] >= GAP_MIN_SECONDS]
    merged = []
    for g in sorted(gaps):
        if merged and g[0] - merged[-1][1] < 1.0:
            merged[-1] = (merged[-1][0], g[1])
        else:
            merged.append(g)
    found = []
    for a, b in merged:
        start = max(0.0, a - 0.3)
        clip = audio[int(start * sr):int((b + 0.3) * sr)]
        segments, _ = model.transcribe(clip, language=language, beam_size=5, word_timestamps=True, vad_filter=False)
        new = collect(list(segments), offset=start)
        log.info("Whisper skipped speech at %.1f-%.1fs: transcribed it again, %d line(s)", a, b, len(new))
        found += new
    return found


def cmd_transcribe(args):
    d = work_dir(args.name)
    model_name = WHISPER_MODELS.get(args.language, WHISPER_MODEL)
    log.info("Transcribing vocals with faster-whisper %s (%s, %s)...", model_name, WHISPER_COMPUTE, WHISPER_DEVICE)
    model = whisper_model(model_name)
    # The original vocals, not vocals_loud.wav: raising the level made Whisper turn
    # breaths into one-word lines without transcribing soft speech any better.
    # The audio, not the file: faster-whisper's file reading (PyAV) breaks with newer PyAV.
    segments, info = model.transcribe(load_mono(d / "vocals.wav", 16000), language=args.language,
                                      vad_filter=True, beam_size=5, word_timestamps=True)
    def collect(segments, offset=0.0):
        """(line, word timings) for each line Whisper heard; times shifted by `offset`."""
        found = []
        for words in split_on_pauses(segments, args.max_gap):
            text = "".join(w.word for w in words).strip()
            if text and is_hallucination(text, words[-1].end - words[0].start):
                log.info("Dropped impossible line (%.2fs): %s", words[-1].end - words[0].start, text)
                continue
            if text:
                found.append(({"start": round(words[0].start + offset, 2), "end": round(words[-1].end + offset, 2),
                               "speaker": "", "source_text": text, "target_text": "", "subtitle": ""},
                              [[w.word.strip(), round(w.start + offset, 2), round(w.end + offset, 2)]
                               for w in words if w.word.strip()]))
        return found

    found = collect(segments)
    # Whisper now and then skips a stretch of speech (a 10 s gap with two lines in it).
    found += missed_speech(model, d, [f[0] for f in found], args.language, collect)
    found.sort(key=lambda f: f[0]["start"])
    rows, timings = [], {}
    for row, words in found:
        row["id"] = len(rows) + 1
        rows.append(row)
        timings[row["id"]] = words

    out = d / "lines.csv"
    if out.exists() and not args.force:
        sys.exit(f"{out} already exists (it may contain your edits). Use --force to overwrite.")
    if args.language == "ur" and not args.no_listen:
        heard = hear_lines(d, rows)               # the AI corrects misheard words, names and English words
        songs = [r for r in rows if r.get("_song")]
        if songs:                                 # sung lines keep the original (the song)
            log.info("Not dubbing %d sung line(s): %s", len(songs), ", ".join(str(r["id"]) for r in songs))
        kept = [r for r in rows if not r.get("_song")]
        renumber = {r["id"]: k + 1 for k, r in enumerate(kept)}
        timings = {renumber[r["id"]]: timings[r["id"]] for r in kept}
        heard = {str(renumber[int(i)]): v for i, v in heard.items() if int(i) in renumber}
        if any(r["source_text"].strip() for r in kept) and len(heard) < len(kept):
            log.warning("The AI could not check %d line(s) for singing; they are checked again at Generate",
                        len(kept) - len(heard))
        for r in kept:
            r["id"] = renumber[r["id"]]
        rows = kept
        if heard:
            write_json(d / "heard.json", heard)
    write_json(d / "words.json", timings)        # word timings, for splitting a line later
    (d / ALIGNED).unlink(missing_ok=True)
    if args.language == "ur":                     # Urdu -> English keeps the actor's pauses
        import gc
        del model
        gc.collect()                              # Whisper's GPU memory, for the word aligner
        try:
            align_lines(d, rows, {r["id"]: r["_pairs"] for r in rows if r.get("_pairs")})
        except Exception as e:  # noqa: BLE001  (pauses are then found as before)
            log.warning("Timing the words failed (%s): pauses are found from the voices instead", e)
        find_parts(d, rows)
    write_lines(d, rows)
    log.info("Wrote %d lines to %s. Fill in `speaker` and `target_text`, then run synth.", len(rows), out)


def cmd_songs(args):
    """Lines Gemini has not listened to yet (it was busy at upload): ask whether they are
    sung; sung lines get the speaker "song" and keep the original audio. Never fails the job."""
    d = work_dir(args.name)
    rows = read_lines(d)
    heard = read_json(d / "heard.json", {})
    todo = [r for r in rows if str(r["id"]) not in heard and r["source_text"].strip()
            and r["speaker"].strip().lower() != SONG and not in_language(r["source_text"], "en")]
    if not todo:
        return
    log.info("Checking %d line(s) for singing (not checked at upload)", len(todo))
    try:
        record = hear_lines(d, todo, songs_only=True)
    except Exception as e:
        log.warning("Song check failed (%r); all lines will be dubbed", e)
        return
    songs = [r for r in todo if r.get("_song")]
    for r in songs:
        r["speaker"] = SONG
        for folder in ("lines", "lines_raw", "rejected"):
            (d / folder / f"line_{r['id']}.wav").unlink(missing_ok=True)
    if songs:
        log.info("Sung line(s) %s keep the original audio", ", ".join(str(r["id"]) for r in songs))
        write_lines(d, rows)
    heard.update(record)
    write_json(d / "heard.json", heard)


# ---------------------------------------------------------------- diarize

DIARIZE_MODEL = os.environ.get("DIARIZE_MODEL", "pyannote/speaker-diarization-community-1")


class SpeakersUnavailable(Exception):
    """Speaker detection cannot run here (no HF_TOKEN, or pyannote.audio not installed)."""


def speaker_turns(audio, speakers=None, progress=None):
    """Who speaks when in 16 kHz mono `audio` (pyannote): [[start, end, label], ...].
    Raises SpeakersUnavailable without HF_TOKEN or pyannote.audio."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SpeakersUnavailable("No HF_TOKEN in .env")
    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError:
        raise SpeakersUnavailable("pyannote.audio is not installed") from None
    device = DIARIZE_DEVICE if DIARIZE_DEVICE == "cpu" or torch.cuda.is_available() else "cpu"
    log.info("Detecting speakers with %s (%s)...", DIARIZE_MODEL, "GPU" if device != "cpu" else "CPU")
    pipeline = Pipeline.from_pretrained(DIARIZE_MODEL, token=token)
    if device != "cpu":
        pipeline.to(torch.device(device))
    kwargs = {"num_speakers": speakers} if speakers else {}
    if progress:
        def hook(*args, total=None, completed=None, **_):
            # Segmentation (called without a step name) is about a third of the time, embeddings the rest.
            if total and completed is not None:
                part = min(1.0, completed / total)
                progress(0.3 + 0.7 * part if args and args[0] == "embeddings" else 0.3 * part)
        kwargs["hook"] = hook
    # Pass the audio in memory: pyannote's own file decoding needs FFmpeg DLLs on Windows.
    out = pipeline({"waveform": torch.from_numpy(audio)[None], "sample_rate": 16000}, **kwargs)
    found = getattr(out, "speaker_diarization", out)
    return [[round(t.start, 2), round(t.end, 2), label] for t, _, label in found.itertracks(yield_label=True)]


def cmd_diarize(args):
    """Find who speaks when (pyannote) and save the turns to voices.json, so the page
    can point out lines where two people talk. Only a hint: on soft or whispered
    speech it cannot reliably tell people apart, so it never sets `speaker` itself.
    Skipped (not an error) without HF_TOKEN or pyannote.audio."""
    d = work_dir(args.name)
    if read_json(d / "voices.json", {}).get("from") == "clipping":
        # A clip from Clipping: its voices were found on the whole video, so the streamer is the
        # same voice as there (in a short clip a game character may talk the most).
        log.info("Speaker detection: using the voices found on the whole video (Clipping)")
        return
    try:
        turns = speaker_turns(load_mono(loud_vocals(d), 16000), args.speakers)
    except SpeakersUnavailable as e:
        log.info("%s: skipping speaker detection", e)
        return
    except Exception as e:                          # a hint only: never fail the job over it
        log.warning("Speaker detection failed (%s); continuing without it", e)
        return
    write_json(d / "voices.json", {"turns": turns})
    flagged = [r["id"] for r in read_lines(d) if line_voices(r, turns)] if (d / "lines.csv").exists() else []
    log.info("Speaker detection: %d speaker(s); two voices heard in line(s) %s",
             len({t[2] for t in turns}), ", ".join(map(str, flagged)) or "none")


# ---------------------------------------------------------------- translate

def google_translate(text, src, dst):
    import json
    import urllib.parse
    import urllib.request

    url = ("https://translate.googleapis.com/translate_a/single?client=gtx&dt=t"
           f"&sl={src}&tl={dst}&q={urllib.parse.quote(text)}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return "".join(chunk[0] for chunk in data[0] if chunk and chunk[0]).strip()


# NLLB-200 runs offline. Its weights are CC-BY-NC (fine for personal use).
NLLB_MODEL = os.environ.get("NLLB_MODEL", "facebook/nllb-200-distilled-600M")
NLLB_CODES = {"en": "eng_Latn", "ur": "urd_Arab", "hi": "hin_Deva"}
_nllb = None


def local_translate(text, src, dst):
    global _nllb
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    if _nllb is None:
        log.info("Loading %s for offline translation...", NLLB_MODEL)
        import torch
        # bfloat16 halves the memory (~1.2 GB) with no audible difference in the translation.
        _nllb = (AutoTokenizer.from_pretrained(NLLB_MODEL),
                 AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL, dtype=torch.bfloat16).eval())
    tokenizer, model = _nllb
    tokenizer.src_lang = NLLB_CODES[src]
    inputs = tokenizer(text, return_tensors="pt")
    out = model.generate(**inputs, forced_bos_token_id=tokenizer.convert_tokens_to_ids(NLLB_CODES[dst]),
                         max_new_tokens=256, num_beams=4)
    return tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()


TRANSLATORS = {"google": google_translate, "local": local_translate}


def is_devanagari(text):
    return any("\u0900" <= c <= "\u097f" for c in text)


def is_urdu_script(text):
    return any("\u0600" <= c <= "\u06ff" or "\u0750" <= c <= "\u077f" for c in text)


def in_language(text, lang):
    """Whether text is already written in `lang` (by script): Urdu/Hindi need their own
    script, English needs Latin letters and no Urdu or Devanagari."""
    if lang == "ur":
        return is_urdu_script(text)
    if lang == "hi":
        return is_devanagari(text)
    return any(c.isascii() and c.isalpha() for c in text) and not (is_urdu_script(text) or is_devanagari(text))


SONG = "song"      # speaker name for a sung line: it keeps the original audio


def keeps_original(row):
    """Lines that are not dubbed: tagged skip, or already in the dub language (the
    subtitle is just the actor's own words, e.g. English said inside an Urdu scene).
    Only a line the actor said in English may keep the original voice: an Urdu line is
    always dubbed, even when tagged skip. (No original text, as with uploaded Urdu
    subtitles of an English video, means the original is English.)"""
    if row.get("keep"):                  # "Remove from dub" in the studio: the original plays
        return True
    source, sub = row["source_text"].strip(), row["subtitle"].strip()
    if row["speaker"].strip().lower() == SONG:       # singing in the video: never dubbed
        return True
    if source and not in_language(source, "en"):
        return False
    return row["speaker"].strip().lower() == "skip" or (bool(sub) and sub == source)


def original_is_english(row, source_lang):
    """Whether this line may fall back to the actor's own voice: only English lines."""
    return source_lang == "en" or in_language(row["source_text"], "en")


ROMAN_PROMPT = """Write each line of this Urdu dialogue in Roman Urdu: Urdu in English letters,
the way Pakistanis text each other (e.g. "Yeh gaari aapki hai?", "Ji, meri hai.").
The lines are in Urdu or Hindi (Devanagari) script. Transliterate only; do not translate or change the words.
- English words and names written in Urdu script go back to their usual English spelling
  (e.g. گرل فرینڈ -> girlfriend, یو ایس بی -> USB). Never swap a name for another word that sounds alike.
- A line given as {{"urdu": ..., "english": ...}} comes with the English it was translated from: use the
  English only to spell names, brands and English words exactly as there (e.g. فیسٹیبلز -> Feastables,
  جی ٹی اے -> GTA). The Roman still follows the Urdu, word for word.
- Use the common spellings: hai, hain, nahi, ke, ki, ka, ko, mein, bhi, toh, yeh, woh, neeche, khel, kya.
Lines (JSON, id -> text):
{lines}"""


def romanize(rows):
    """Fill `roman` for lines whose original is in Urdu or Hindi script, with Gemini.
    Without it (no key, Gemini busy) the page shows the original script instead."""
    import json
    todo = {str(r["id"]): r["source_text"] for r in rows
            if not r["roman"].strip() and (is_urdu_script(r["source_text"]) or is_devanagari(r["source_text"]))}
    if not todo or not (os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY")):
        return
    schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "id": {"type": "INTEGER"}, "roman": {"type": "STRING"}}, "required": ["id", "roman"]}}
    by_id = {str(r["id"]): r for r in rows}
    ids = list(todo)
    for i in range(0, len(ids), 40):
        batch = {j: todo[j] for j in ids[i:i + 40]}
        try:
            for item in ai_json(ROMAN_PROMPT.format(lines=json.dumps(batch, ensure_ascii=False, indent=1)), schema):
                r = by_id.get(str(item.get("id")))
                if r is not None and str(r["id"]) in batch:
                    r["roman"] = (item.get("roman") or "").strip()
        except RuntimeError as e:
            log.warning("Roman Urdu failed (%s); the page shows the original script", e)
            return
    log.info("Wrote Roman Urdu for %d lines", sum(1 for j in todo if by_id[j]["roman"]))


# Subtitles are shown in Roman Urdu, never in Urdu script: "Urdu" means the language you hear.
# The voice still speaks from the Urdu script (it pronounces it correctly); only what is read
# (subtitle files, the page, burned-in captions) is Roman. Cached per job, so each text is
# sent to Gemini once.
ROMAN_SUBS = "roman_subs.json"


def needs_roman(text):
    return is_urdu_script(text) or is_devanagari(text)


def roman_texts(texts, cache_path=None, hints=None):
    """Roman Urdu for each text in Urdu or Hindi script (other texts are returned as they are).
    A text Gemini could not do keeps its script. `hints`: {text: the English it was translated
    from}, so names and brands keep their English spelling ("Feastables", not "vegetables")."""
    import json
    cache = read_json(cache_path, {}) if cache_path else {}
    hints = hints or {}
    todo = [t for t in dict.fromkeys(texts) if t.strip() and needs_roman(t) and t not in cache]
    if todo and (os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY")):
        schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
            "id": {"type": "INTEGER"}, "roman": {"type": "STRING"}}, "required": ["id", "roman"]}}
        for i in range(0, len(todo), 40):
            batch = {str(k): t for k, t in enumerate(todo[i:i + 40])}
            sent = {k: {"urdu": t, "english": hints[t]} if hints.get(t) else t for k, t in batch.items()}
            try:
                items = ai_json(ROMAN_PROMPT.format(lines=json.dumps(sent, ensure_ascii=False, indent=1)), schema)
            except RuntimeError as e:
                log.warning("Roman Urdu subtitles failed (%s); those lines keep the Urdu script", e)
                break
            for item in items:
                key, roman = str(item.get("id")), (item.get("roman") or "").strip()
                if key in batch and roman and not needs_roman(roman):
                    cache[batch[key]] = roman
        if cache_path:
            Path(cache_path).write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return [cache.get(t, t) if needs_roman(t) else t for t in texts]


def roman_for_edit(texts, cache_path, fetch=True, hints=None):
    """Each Urdu-script dub line as the page shows it for editing: Roman Urdu, part by part (the
    " | " between parts kept). None for a line with a part that has no Roman (fetch=False:
    only what is cached, no Gemini call). `hints`: {text: its English original}."""
    split = [[plain(p) for p in split_parts(t.replace("~", "").replace("*", ""))] for t in texts]
    parts = [p for ps in split for p in ps if p]
    if fetch:
        part_hints = {p: (hints or {}).get(t) for t, ps in zip(texts, split) for p in ps if p}
        romans = dict(zip(parts, roman_texts(parts, cache_path, part_hints)))
    else:
        cache = read_json(Path(cache_path), {})
        romans = {p: (cache.get(p) if needs_roman(p) else p) for p in parts}
    out = []
    for ps in split:
        rs = [romans.get(p) for p in ps if p]
        out.append(None if not rs or any(r is None or needs_roman(r) for r in rs) else " | ".join(rs))
    return out


URDU_FROM_ROMAN_PROMPT = """These dubbing lines are Urdu written in English letters (Roman Urdu). Write each
one in Urdu script, word for word, exactly as it will be spoken: do not translate, add or drop
words. Write English words in Urdu script too, as Pakistanis do (e.g. "timer" -> ٹائمر,
"USB" -> یو ایس بی). Keep every " | " exactly where it is.
Lines (JSON, id -> text):
{lines}"""


def urdu_from_roman(texts, cache_path):
    """Urdu script (for the voice) for lines typed in Roman Urdu. The Roman is remembered as
    their subtitles (ROMAN_SUBS), so the subtitles show exactly what was typed."""
    import json
    schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "id": {"type": "INTEGER"}, "urdu": {"type": "STRING"}}, "required": ["id", "urdu"]}}
    clean = [t.replace("~", "").replace("*", "").strip() for t in texts]
    out = [None] * len(clean)
    for i in range(0, len(clean), 30):
        batch = {str(k): clean[k] for k in range(i, min(i + 30, len(clean)))}
        for attempt in range(2):
            todo = {k: v for k, v in batch.items() if out[int(k)] is None}
            if not todo:
                break
            for item in ai_json(URDU_FROM_ROMAN_PROMPT.format(lines=json.dumps(todo, ensure_ascii=False, indent=1)),
                                schema, temperature=0.2):
                k, urdu = str(item.get("id")), (item.get("urdu") or "").strip()
                if k in todo and is_urdu_script(urdu) and urdu.count("|") == todo[k].count("|"):
                    out[int(k)] = urdu
    missing = [clean[k] for k, u in enumerate(out) if u is None]
    if missing:
        raise RuntimeError(f"Could not write this line in Urdu script for the voice: {missing[0][:60]}")
    cache = read_json(Path(cache_path), {})
    for roman, urdu in zip(clean, out):
        cache[plain(urdu)] = plain(roman)
        for pu, pr in zip(split_parts(urdu), split_parts(roman)):
            if pu and pr:
                cache[plain(pu)] = plain(pr)
    Path(cache_path).write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


ROMAN_WORDS_PROMPT = """Write these Urdu words in Roman Urdu: Urdu in English letters, the way
Pakistanis text each other (e.g. "yeh", "gaari", "aapki", "hai"). Each line is a list of words.
Answer with exactly as many words as each line has, in the same order: one Roman word for each
Urdu word. Keep English words as they are. Transliterate only; do not translate.
Lines (JSON, id -> words):
{lines}"""


def roman_word_lists(lists):
    """Roman Urdu, word for word, for lists of Urdu-script words (captions that light up each
    spoken word). None for a list Gemini answered with a different number of words."""
    import json
    out = [None] * len(lists)
    todo = [i for i, ws in enumerate(lists) if any(needs_roman(w) for w in ws)]
    for i, ws in enumerate(lists):
        if i not in todo:
            out[i] = list(ws)
    if not todo or not (os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY")):
        return out
    schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "id": {"type": "INTEGER"}, "words": {"type": "ARRAY", "items": {"type": "STRING"}}},
        "required": ["id", "words"]}}
    for k in range(0, len(todo), 30):
        batch = {str(i): lists[i] for i in todo[k:k + 30]}
        try:
            items = ai_json(ROMAN_WORDS_PROMPT.format(lines=json.dumps(batch, ensure_ascii=False)), schema)
        except RuntimeError as e:
            log.warning("Roman Urdu words failed (%s)", e)
            break
        for item in items:
            key, words = str(item.get("id")), [w.strip() for w in item.get("words") or []]
            if key in batch and len(words) == len(batch[key]) and all(w and not needs_roman(w) for w in words):
                out[int(key)] = words
    return out


def cmd_translate(args):
    """Draft translations for empty cells. Meant as a first draft: review it for
    natural spoken phrasing and length before synth.

    With --subtitles ur, `subtitle` gets Urdu (Urdu script) and `target_text` gets
    that same Urdu converted to Devanagari, because XTTS only speaks Hindustani
    from Devanagari text. Urdu -> Hindi keeps most of the vocabulary (they are one
    spoken language), so the voice says what the subtitle shows. Lines that only
    have a subtitle (imported from a file) get just that conversion.

    --engine google uses Google Translate (online); --engine local uses NLLB offline;
    --engine gemini translates the whole script at once, sized to each actor's timing
    (falls back to Google for lines it could not do).

    When the subtitles are also the spoken language (--target = --subtitles, e.g. en),
    `target_text` is simply the subtitle."""
    d = work_dir(args.name)
    rows = read_lines(d)
    # Gemini only writes subtitles; script conversion (Urdu -> Devanagari for XTTS) uses Google.
    translate = TRANSLATORS["google" if args.engine in ("gemini", "openai") else args.engine]
    sub_lang = args.subtitles or "ur"
    target = args.target or ("hi" if sub_lang == "ur" else sub_lang)

    if args.subtitles:
        for r in rows:
            # Lines the actor already said in the subtitle language (English inside an Urdu
            # scene) are copied as they are; synth keeps the original voice for them.
            if not r["subtitle"].strip() and r["source_text"].strip() and in_language(r["source_text"], sub_lang):
                r["subtitle"] = r["source_text"].strip()

    if args.source == "ur":
        # Roman Urdu first: the page shows it, and the word aligner reads it to find the
        # words the actor stretched or stressed, which Gemini then mirrors in English.
        romanize(rows)
        if any(r.get("effects") is None for r in rows):        # once, at upload
            try:
                find_effects(d, rows)
            except Exception as e:
                log.warning("Finding stretched words failed (%s); continuing without", e)

    if args.engine in ("gemini", "openai") and args.subtitles:
        # ChatGPT (when chosen) or Gemini writes the lines, sized to each actor's timing; lines
        # neither could do get Google Translate below.
        title = read_json(d / "status.json", {}).get("filename")
        todo = [int(r["id"]) for r in rows if not r["subtitle"].strip() and r["source_text"].strip()]
        # The whole scene first (natural sentences, then cut to each line's time); single lines
        # it missed are written one by one below, then Google Translate.
        try:
            for line_id, res in adapt_lines(rows, todo, source=args.source, target=sub_lang,
                                            provider=args.engine, title=title).items():
                next(r for r in rows if int(r["id"]) == line_id)["subtitle"] = res["text"]
        except RuntimeError as e:
            log.warning("Whole-scene translation failed (%s); writing the lines one by one", e)
        todo = [i for i in todo if not next(r for r in rows if int(r["id"]) == i)["subtitle"].strip()]
        for i in range(0, len(todo), 20):
            batch = todo[i:i + 20]
            try:
                for line_id, res in fit_lines(rows, {j: "" for j in batch}, source=args.source, target=sub_lang,
                                              provider=args.engine, title=title).items():
                    next(r for r in rows if int(r["id"]) == line_id)["subtitle"] = res["text"]
            except RuntimeError as e:
                log.warning("AI translation failed (%s); using Google Translate for these lines", e)
        log.info("%s translated %d of %d lines", "ChatGPT" if args.engine == "openai" else "Gemini",
                 sum(1 for r in rows if int(r["id"]) in todo and r["subtitle"].strip()), len(todo))

    done = 0
    for r in rows:
        try:
            if args.subtitles and not r["subtitle"].strip() and r["source_text"].strip():
                src = "hi" if is_devanagari(r["source_text"]) else args.source   # Urdu written in Hindi script
                r["subtitle"] = translate(r["source_text"], src, args.subtitles)
            if not r["target_text"].strip():
                if sub_lang == target and r["subtitle"].strip():
                    r["target_text"] = r["subtitle"]          # subtitles are spoken as they are
                elif is_devanagari(r["subtitle"]):
                    r["target_text"] = r["subtitle"]          # Hindi subtitles can be spoken as they are
                elif r["subtitle"].strip():
                    r["target_text"] = translate(r["subtitle"], sub_lang, target)
                elif r["source_text"].strip():
                    r["target_text"] = translate(r["source_text"], args.source, target)
                else:
                    continue
            done += 1
        except Exception as e:
            log.warning("line %s: translation failed (%s); fill it in by hand", r["id"], e)
    if args.source == "ur":
        romanize(rows)
        # Lines with pauses: one piece per part of the actor, so the dub pauses where they do.
        normalize_parts(rows, use_ai=True, provider=args.engine if args.engine in ("gemini", "openai") else None)
    write_lines(d, rows)
    log.info("Translated %d lines with %s. Review lines.csv, then run synth.", done, args.engine)


# ---------------------------------------------------------------- import-subs

SPEAKER_TAG = r"\[\s*speaker\s*(\d+)\s*\]|^\s*speaker\s*(\d+)\s*:"


def parse_cues(text):
    """Cues from an .srt or .vtt file as dicts {start, end, parts}. Each part is one
    speaker's text, as (text, speaker): a cue line starting with "-" begins a new part
    (the subtitle convention for a second speaker), other lines continue the current
    one. Speaker tags ("[Speaker 0]" on the timing line or before the text, as
    ElevenLabs writes them) become "Speaker 0"; formatting tags are dropped."""
    import re

    def seconds(ts):
        h, m, rest = ([0] + ts.replace(",", ".").split(":"))[-3:]
        return int(h) * 3600 + int(m) * 60 + float(rest)

    def speaker_of(s):
        m = re.search(SPEAKER_TAG, s, re.I)
        return (f"Speaker {m.group(1) or m.group(2)}", re.sub(SPEAKER_TAG, "", s, flags=re.I)) if m else (None, s)

    timing = re.compile(r"((?:\d+:)?\d{1,2}:\d{2}[.,]\d{1,3})\s*-->\s*((?:\d+:)?\d{1,2}:\d{2}[.,]\d{1,3})")
    cues = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("﻿", "")):
        lines = block.strip().split("\n")
        for i, line in enumerate(lines):
            m = timing.search(line)
            if not m:
                continue
            cue_speaker, _ = speaker_of(line[m.end():])
            parts = []
            for raw in lines[i + 1:]:
                raw = re.sub(r"<[^>]+>|\{[^}]+\}", "", raw).strip()
                new_part = raw.startswith(("-", "–")) or not parts
                raw = raw.lstrip("-–").strip()
                speaker, raw = speaker_of(raw)
                raw = raw.strip()
                if not raw:
                    continue
                if new_part:
                    parts.append([raw, speaker or cue_speaker])
                else:
                    parts[-1][0] += " " + raw
                    parts[-1][1] = parts[-1][1] or speaker
            parts = [(re.sub(r"\s+", " ", t).strip(), s) for t, s in parts]
            if parts:
                cues.append({"start": seconds(m.group(1)), "end": seconds(m.group(2)), "parts": parts})
            break
    return sorted(cues, key=lambda c: c["start"])


def parse_subtitles(text):
    """Cues from an .srt or .vtt file as (start, end, text), each cue joined into one line."""
    return [(c["start"], c["end"], " ".join(t for t, _ in c["parts"])) for c in parse_cues(text)]


def clean_spoken(text):
    """A subtitle part as spoken words: sound labels like [संगीत की आवाज़] or (music)
    removed, and a Hindi full stop after English-only text made a period."""
    import re
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)|♪", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" -–")
    if not any("ऀ" <= c <= "ॿ" and c not in "।॥" for c in text):
        text = text.replace("।", ".").replace("॥", ".")
    return text.strip() if any(c.isalnum() for c in text) else ""


def voiced(audio, sr, a, b, floor_db=-45.0, frame=0.02):
    """Seconds (first, last) within [a, b] where the voice track is above floor_db,
    or None if it is silent there. Used on vocals_loud.wav, where speech sits at -20 dB."""
    i, j = int(a * sr), int(b * sr)
    n = int(frame * sr)
    chunk = audio[i:j]
    if len(chunk) < n:
        return None
    frames = chunk[: len(chunk) // n * n].reshape(-1, n)
    loud = np.nonzero(20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9) > floor_db)[0]
    if not len(loud):
        return None
    return a + loud[0] * frame, a + (loud[-1] + 1) * frame


def quietest_point(audio, sr, a, b, guess, reach=0.5, window=0.1):
    """Where to cut between two speakers: the quietest moment within `reach` seconds
    of the guess (a proportional split by text length), kept inside (a, b)."""
    lo, hi = max(a + window, guess - reach), min(b - window, guess + reach)
    if hi <= lo:
        return guess
    best, best_level = guess, None
    t = lo
    while t <= hi:
        seg = audio[int((t - window / 2) * sr): int((t + window / 2) * sr)]
        level = float(np.mean(seg ** 2)) if len(seg) else 0.0
        if best_level is None or level < best_level:
            best, best_level = t, level
        t += 0.02
    return best


FRAGMENT_SECONDS = 0.3     # cues this short right after another one are the end of its sentence


def speech_span(turns, a, b):
    """First and last moment of speech within [a, b] according to the speaker-detection
    turns (which ignore music and singing), or None if it found no speech there."""
    inside = [(max(s, a), min(e, b)) for s, e, _ in turns if min(e, b) > max(s, a)]
    return (min(s for s, _ in inside), max(e for _, e in inside)) if inside else None


def subtitle_lines(cues, audio, sr, turns=()):
    """Spoken lines from subtitle cues of the original dialogue: sound labels dropped,
    tiny leftover fragments joined to the cue before, cues with several speakers ("-")
    split at the quietest moment, and each line trimmed to where the voice is heard:
    by the speaker-detection turns when there are any (a cue that also covers music
    then shrinks to the words), else by the loudness of the voice track."""
    kept = []
    for c in cues:
        parts = [(clean_spoken(t), s) for t, s in c["parts"]]
        parts = [(t, s) for t, s in parts if t]
        if not parts:
            continue
        if (kept and len(parts) == 1 and c["end"] - c["start"] < FRAGMENT_SECONDS
                and c["start"] - kept[-1]["end"] < FRAGMENT_SECONDS):
            last_text, last_speaker = kept[-1]["parts"][-1]
            kept[-1]["parts"][-1] = (f"{last_text} {parts[0][0]}", last_speaker)
            kept[-1]["end"] = c["end"]
            continue
        kept.append({"start": c["start"], "end": c["end"], "parts": parts})

    lines = []
    for c in kept:
        a, b, parts = c["start"], c["end"], c["parts"]
        total = sum(len(t) for t, _ in parts)
        cuts, done = [a], 0
        for t, _ in parts[:-1]:
            done += len(t)
            cuts.append(quietest_point(audio, sr, cuts[-1], b, a + (b - a) * done / total))
        cuts.append(b)
        for (t, speaker), start, end in zip(parts, cuts, cuts[1:]):
            span = (speech_span(turns, start, end) if turns else None) or voiced(audio, sr, start, end)
            if span:            # trim to the voice, with a little air either side
                start, end = max(start, span[0] - 0.1), min(end, span[1] + 0.1)
            lines.append({"start": round(start, 2), "end": round(max(end, start + 0.2), 2),
                          "speaker": speaker or "", "source_text": t})
    return lines


# ---------------------------------------------------------------- parts (pauses inside a line)

PAUSE_SECONDS = 0.30       # a silence this long inside a line is a pause the dub keeps
PART_MIN_SECONDS = 0.5     # shorter parts are joined to a neighbour: the voice model garbles tiny clips
PART_MIN_SYLLABLES = 3
ALIGN_WORD_MAX = 1.5       # a forced-aligned word longer than this means the alignment lost its place
LONG_PAUSE_SECONDS = 0.6   # a part next to a pause this long is kept however short ("aap ko... hate karta hoon")
MAX_PARTS = 4


def _merge_spans(spans, gap):
    merged = []
    for s, e in sorted(spans):
        if merged and s - merged[-1][1] < gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def _quiet(audio, sr, a, b, floor_db=-45.0):
    """Whether the voice track is (mostly) silent between a and b."""
    if b - a < 0.1:
        return False
    chunk = audio[int(a * sr): int(b * sr)]
    n = int(0.02 * sr)
    frames = chunk[: len(chunk) // n * n].reshape(-1, n)
    if not len(frames):
        return False
    levels = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9)
    return float(np.mean(levels > floor_db)) < 0.3


EDGE_REACH = 0.25          # how far (s) a pause's edge may move to where the voice really stops / starts


def _frame_levels(audio, sr, a, b, step=0.01):
    """Loudness (dB) of each `step` of the voice track in [a, b], and the level under which it is
    not speech: 30 dB under the stretch's speech (and never under -45 dB). None if too short."""
    n = int(step * sr)
    chunk = audio[int(a * sr): int(b * sr)]
    frames = chunk[: len(chunk) // n * n].reshape(-1, n)
    if not len(frames):
        return None, None
    level = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9)
    return level, max(-45.0, float(np.percentile(level, 90)) - 30)


def voiced_words(aligned, audio, sr, a, b, step=0.01):
    """The aligned words' spans, each shrunk to where its voice is heard: the aligner sometimes
    stretches a word over the silence after it (a last word "said" for 1.2 s), which would hide
    the pause. A word with no voice heard keeps its span."""
    level, floor = _frame_levels(audio, sr, a, b, step)
    out = []
    for _, ws, we in aligned:
        ws, we = max(ws, a), min(we, b)
        if we <= ws:
            continue
        if level is not None:
            i0, i1 = max(0, int((ws - a) / step)), min(len(level), int(np.ceil((we - a) / step)))
            loud = np.flatnonzero(level[i0:i1] > floor)
            if len(loud):
                ws, we = a + (i0 + loud[0]) * step, a + (i0 + loud[-1] + 1) * step
        out.append((ws, we))
    return out


def refine_edges(spans, audio, sr, a, b, step=0.01):
    """Pause edges to the 10 ms from the voice track: each speech stretch ends where the voice
    really falls silent (the aligner ends a word at its last letter, before the sound dies away)
    and starts where it really begins, never past the middle of the pause, nor outside [a, b]."""
    level, floor = _frame_levels(audio, sr, a, b, step)
    if level is None or not spans:
        return spans
    loud = lambda t: 0 <= int((t - a) / step) < len(level) and level[int((t - a) / step)] > floor
    out = [list(x) for x in spans]
    for k, sp in enumerate(out):
        lo = out[k - 1][1] if k else a                          # the previous stretch's end
        hi = out[k + 1][0] if k + 1 < len(out) else b
        mid_before = (lo + sp[0]) / 2 if k else a
        mid_after = (sp[1] + hi) / 2 if k + 1 < len(out) else b
        s, e = sp
        while s - step >= max(mid_before, sp[0] - EDGE_REACH) and loud(s - step):
            s -= step
        while e + step <= min(mid_after, sp[1] + EDGE_REACH) and loud(e):
            e += step
        out[k] = [round(s, 2), round(e, 2)]
    return out


def spoken_spans(row, turns, timed, audio, sr, aligned=None):
    """Stretches of speech inside a line, split at pauses of PAUSE_SECONDS or more.
    From the forced-aligned word times if there are any (align_lines: exact, with the pauses
    between words), else the speaker-detection turns (they ignore music), else Whisper's word
    times, else the loudness of the voice track. A pause only counts if the voice track is also
    quiet there, so a soft word the detector missed does not split a line."""
    a, b = row["start"], row["end"]
    if aligned:
        lo = max(0.0, a - 0.1)
        spans = voiced_words(aligned, audio, sr, lo, b)
        if spans:
            spans = refine_edges(_merge_spans(spans, PAUSE_SECONDS), audio, sr, lo, b)
            # Measured again on the real edges: a gap the aligner showed may be a breath once the
            # sound dying away is counted.
            return _merge_spans(spans, PAUSE_SECONDS)
    spans = [(max(s, a), min(e, b)) for s, e, _ in turns if min(e, b) > max(s, a)] if turns else []
    if not spans and timed:
        spans = [(max(ws, a), min(we, b)) for _, ws, we in timed if min(we, b) > max(ws, a)]
    if not spans:
        n = int(0.02 * sr)
        chunk = audio[int(a * sr): int(b * sr)]
        frames = chunk[: len(chunk) // n * n].reshape(-1, n)
        loud = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9) > -45.0 if len(frames) else []
        spans = [(a + i * 0.02, a + (i + 1) * 0.02) for i, on in enumerate(loud) if on]
    spans = _merge_spans(spans, PAUSE_SECONDS)
    real = [spans[0]] if spans else []
    for s, e in spans[1:]:
        if _quiet(audio, sr, real[-1][1], s):
            real.append([s, e])
        else:
            real[-1][1] = e
    return real


SHORT_PAUSE_SECONDS = 0.06   # at a comma or full stop, a silence this short is already a pause
PUNCTUATION_REACH = 0.4      # how far from where the punctuation should fall to look for it


def punctuation_pauses(row, spans, words, timed, audio, sr, floor_db=-40.0, exact=False):
    """Split spans at short pauses after punctuation ("Aap hata denge please, | humein...").
    Speakers often mark a comma or full stop with only ~0.1 s of silence and a change of
    melody, too short for PAUSE_SECONDS. Where the text has punctuation, the longest
    silence of SHORT_PAUSE_SECONDS or more near where that word ends (by Whisper's word
    times, else by its share of the syllables) becomes a pause too. Gaps between words
    without punctuation are left alone, so lines are not chopped at every word.
    `exact`: the word times are forced-aligned, so the silence is looked for only between the
    punctuated word and the next one, never inside a word."""
    if not spans:
        return spans
    step = 0.01
    n = int(step * sr)
    a = row["start"]
    chunk = audio[int(a * sr): int(row["end"] * sr)]
    frames = chunk[: len(chunk) // n * n].reshape(-1, n)
    if not len(frames):
        return spans
    quiet = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9) < floor_db

    # Where each word ends, in seconds: from Whisper, or spread over the speech by syllables.
    starts = None
    if timed and len(timed) == len(words):
        ends = [we for _, _, we in timed]
        starts = [ws for _, ws, _ in timed][1:] + [row["end"]] if exact else None
    else:
        sizes = [syllables(w) or 1 for w in words]
        total, speech = sum(sizes), sum(e - s for s, e in spans)
        ends, done = [], 0
        for size in sizes:
            done += size
            left = done / total * speech          # seconds of speech up to this word's end
            for s, e in spans:
                if left <= e - s:
                    ends.append(s + left)
                    break
                left -= e - s
            else:
                ends.append(spans[-1][1])

    spans = [list(x) for x in spans]
    for j, (word, guess) in enumerate(zip(words[:-1], ends[:-1])):
        if word[-1:] not in ".?!।؟۔,،":
            continue
        k = next((i for i, (s, e) in enumerate(spans) if s < guess < e), None)
        if k is None:
            continue                                # already at a pause
        s, e = spans[k]
        if starts:      # between this word's end and the next word's start
            lo, hi = max(s + 0.1, guess - 0.05), min(e - 0.1, max(guess, starts[j]) + 0.05)
        else:
            lo = max(s + 0.1, guess - PUNCTUATION_REACH)
            hi = min(e - 0.1, guess + PUNCTUATION_REACH)
        best, run_start = None, None
        for i in range(int((lo - a) / step), int((hi - a) / step) + 1):
            if 0 <= i < len(quiet) and quiet[i]:
                run_start = i if run_start is None else run_start
                if best is None or i - run_start > best[1] - best[0]:
                    best = (run_start, i)
            else:
                run_start = None
        if best and (best[1] - best[0] + 1) * step >= SHORT_PAUSE_SECONDS:
            gap_start, gap_end = a + best[0] * step, a + (best[1] + 1) * step
            spans[k:k + 1] = [[s, gap_start], [gap_end, e]]
    return spans


def _split_words(words, spans, timed):
    """Divide the line's words over the spans: by Whisper's word times when they match
    the text, else in proportion to syllables vs time, preferring cuts after punctuation."""
    import itertools

    if timed and len(timed) == len(words):
        groups = [[] for _ in spans]
        for word, (_, ws, we) in zip(words, timed):
            mid = (ws + we) / 2
            k = min(range(len(spans)), key=lambda i: 0 if spans[i][0] <= mid <= spans[i][1]
                    else min(abs(mid - spans[i][0]), abs(mid - spans[i][1])))
            groups[k].append(word)
        return groups
    if len(words) < len(spans):
        return None
    sizes = [syllables(w) or 1 for w in words]
    total, durations = sum(sizes), [e - s for s, e in spans]
    shares = list(itertools.accumulate(d / sum(durations) for d in durations))[:-1]
    best = None
    for cuts in itertools.combinations(range(1, len(words)), len(spans) - 1):
        cost = 0.0
        for cut, share in zip(cuts, shares):
            cost += abs(sum(sizes[:cut]) / total - share)
            end = words[cut - 1][-1:]
            cost -= 0.3 if end in ".?!।؟۔" else 0.1 if end in ",،" else 0   # people pause at sentence ends
        if best is None or cost < best[0]:
            best = (cost, cuts)
    bounds = (0, *best[1], len(words))
    return [words[i:j] for i, j in zip(bounds, bounds[1:])]


def line_parts(row, turns, timed, audio, sr, aligned=None):
    """The parts of a line between the actor's pauses, as [[start, end, text], ...], or []
    when the line is spoken in one go. Parts too short to dub well, or beyond MAX_PARTS,
    are joined to the neighbour across the shortest pause. `aligned`: the line's words with
    their forced-aligned times (align_lines), the most exact source; `timed`: Whisper's."""
    words = row["source_text"].split()
    # Not trusted: a word count that differs from the text, or a word stretched over seconds
    # (the aligner lost its place: music, another voice, or a misheard word).
    if aligned and (len(aligned) != len(words) or any(we - ws > ALIGN_WORD_MAX for _, ws, we in aligned)):
        aligned = None
    timed = aligned or timed
    spans = spoken_spans(row, turns, timed, audio, sr, aligned)
    spans = punctuation_pauses(row, spans, words, timed, audio, sr, exact=bool(aligned))
    while len(spans) > 1:
        groups = _split_words(words, spans, timed)
        bad = None
        if groups is None:
            bad = 0
        else:
            for k, ((s, e), group) in enumerate(zip(spans, groups)):
                # A short part is joined to a neighbour, unless the actor paused long next to it:
                # a pause that long is seen on screen, so the dub must keep it too.
                pause = max(spans[k][0] - spans[k - 1][1] if k else 0.0,
                            spans[k + 1][0] - spans[k][1] if k + 1 < len(spans) else 0.0)
                short = e - s < PART_MIN_SECONDS or syllables(" ".join(group)) < PART_MIN_SYLLABLES
                # Only with forced-aligned words: otherwise which words fall in a short part is a guess.
                if not group or (short and (pause < LONG_PAUSE_SECONDS or not aligned)):
                    bad = k
                    break
        if bad is None and len(spans) <= MAX_PARTS:
            return [[round(s, 2), round(e, 2), " ".join(g)] for (s, e), g in zip(spans, groups)]
        if bad is None:      # too many parts: join across the shortest pause
            k = min(range(len(spans) - 1), key=lambda i: spans[i + 1][0] - spans[i][1])
        else:                # join the bad part to the neighbour across the shorter pause
            left = spans[bad][0] - spans[bad - 1][1] if bad > 0 else float("inf")
            right = spans[bad + 1][0] - spans[bad][1] if bad < len(spans) - 1 else float("inf")
            k = bad - 1 if left <= right else bad
        spans[k:k + 2] = [[spans[k][0], spans[k + 1][1]]]
    return []


def find_parts(d, rows, ids=None):
    """Fill `parts` for the lines of an Urdu video (all lines, or just `ids`)."""
    turns = read_json(d / "voices.json", {}).get("turns", [])
    timings = read_json(d / "words.json", {})
    aligned = read_json(d / ALIGNED, {})
    sr = 16000
    audio = load_mono(loud_vocals(d), sr)
    for r in rows:
        if ids is not None and str(r["id"]) not in {str(i) for i in ids}:
            continue
        text = r["source_text"].strip()
        # Lines already in English keep the actor's own voice: nothing to dub in parts.
        r["parts"] = line_parts(r, turns, timings.get(str(r["id"])), audio, sr, aligned.get(str(r["id"]))) \
            if text and not in_language(text, "en") else []
    found = [r for r in rows if r["parts"]]
    log.info("Pauses inside lines: %s", ", ".join(f"line {r['id']} ({len(r['parts'])} parts)" for r in found) or "none")
    return rows


def speaking_seconds(row):
    """How long the actor spoke in a line, without its inner pauses."""
    parts = row.get("parts") or []
    return sum(e - s for s, e, _ in parts) if parts else row["end"] - row["start"]


def split_parts(text):
    """A dub line written in parts: "Yes, it's mine. | Could you move it?" -> two parts."""
    return [p.strip() for p in text.split("|")]


def plain(text):
    """A dub line without its part marks (|) and word-effect marks (~ *), as it is
    heard and shown in subtitles."""
    return " ".join(p for p in split_parts(text.replace("~", "").replace("*", "")) if p)


def parts_text(row, text):
    """The dub text of a line with pauses as exactly one piece per part of the actor ("a | b | c"),
    so each piece is spoken where the actor's part is and the actor's pauses are kept to the
    millisecond. A text already in that many pieces is kept as it is. Any other (the AI wrote it
    in one piece, or with the wrong number of pieces) is cut at the word boundaries that best
    match each part's share of the speaking time, preferring commas and full stops, never inside
    a ~stretched~ or *stressed* mark. Lines without parts are returned unchanged.
    Returns (text, note): note is None when nothing changed, else what was done (for the log)."""
    import itertools
    import re

    parts = row.get("parts") or []
    if len(parts) < 2 or not (text or "").strip():
        return text, None
    pieces = split_parts(text)
    if len(pieces) == len(parts) and all(pieces):
        return text, None
    words = " ".join(p for p in pieces if p).split()
    if len(words) < len(parts):
        return text, f"only {len(words)} word(s) for {len(parts)} parts: left in one piece"
    # No cut inside a mark that spans several words ("~so pretty~").
    allowed, open_mark = [], None
    for k, w in enumerate(words[:-1]):
        for m in re.findall(r"[~*]", w):
            open_mark = None if open_mark == m else (open_mark or m)
        if open_mark is None:
            allowed.append(k + 1)                 # a cut before words[k + 1]
    if len(allowed) < len(parts) - 1:
        return text, "no place to cut between the marked words: left in one piece"
    sizes = [max(syllables(plain(w)), 1) for w in words]
    total = sum(sizes)
    durations = [max(e - s, 0.05) for s, e, _ in parts]
    shares = list(itertools.accumulate(x / sum(durations) for x in durations))[:-1]
    best = None
    for cuts in itertools.combinations(allowed, len(parts) - 1):
        cost = 0.0
        for cut, share in zip(cuts, shares):
            cost += abs(sum(sizes[:cut]) / total - share)
            end = plain(words[cut - 1])[-1:]
            cost -= 0.15 if end in ".?!؟۔" else 0.1 if end in ",،;:" else 0   # people pause at punctuation
        if best is None or cost < best[0]:
            best = (cost, cuts)
    bounds = (0, *best[1], len(words))
    joined = " | ".join(" ".join(words[a:b]) for a, b in zip(bounds, bounds[1:]))
    return joined, f"cut into {len(parts)} pieces at the actor's pauses"


SPLIT_PIECES_PROMPT = """Each dubbing line below will be spoken over an actor's timing. The actor paused
inside the line: "parts" lists, in order, what the actor said in each part (in Urdu, with Roman
Urdu if known) and how many seconds it took. Cut the English "line" into exactly that many
pieces, in order, so that each piece says what the matching part says (Urdu puts the verb last,
so match by meaning, not by word order or length).
Use the line's words exactly as they are: do not add, drop, change or reorder any word; only
choose where to cut. Every piece must have at least one word.
Lines (JSON):
{lines}"""


def ai_split_parts(rows, ids, provider=None):
    """Cut the dub text of lines `ids` (lines with parts) into one piece per part, by meaning, with
    the AI. Only answers that keep the words exactly as they were are used. Returns id -> text."""
    by_id = {int(r["id"]): r for r in rows}
    schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "id": {"type": "INTEGER"}, "pieces": {"type": "ARRAY", "items": {"type": "STRING"}}},
        "required": ["id", "pieces"]}}
    out = {}
    todo = [i for i in ids if i in by_id and len(by_id[i].get("parts") or []) > 1]
    for k in range(0, len(todo), 25):
        batch = []
        for i in todo[k:k + 25]:
            r = by_id[i]
            romans = split_parts(r.get("roman") or "")
            batch.append({"id": i, "line": " ".join(p for p in split_parts(r["subtitle"]) if p),
                          "parts": [{"said": t, "seconds": round(e - s, 2)} for s, e, t in r["parts"]],
                          **({"roman": r["roman"]} if r.get("roman") and len(romans) == 1 else {})})
        try:
            answer = ai_json(SPLIT_PIECES_PROMPT.format(lines=json.dumps(batch, ensure_ascii=False, indent=1)),
                             schema, provider, temperature=0.2)
        except RuntimeError as e:
            log.warning("The AI could not cut lines into parts (%s): cutting by length instead", e)
            continue
        for item in answer:
            i = int(item.get("id", -1))
            r = by_id.get(i)
            if r is None or i not in todo[k:k + 25]:
                continue
            pieces = [p.strip() for p in item.get("pieces") or []]
            words = " ".join(p for p in split_parts(r["subtitle"]) if p).split()
            if (len(pieces) == len(r["parts"]) and all(pieces) and "|" not in "".join(pieces)
                    and " ".join(pieces).split() == words):
                out[i] = " | ".join(pieces)
            else:
                log.info("line %s: the AI's cut changed the words or the number of pieces: cutting by length", i)
    return out


def normalize_parts(rows, ids=None, use_ai=False, provider=None):
    """Every line with pauses (or those in `ids`) gets its `subtitle` in one piece per part, in
    place; target_text follows when it was the same text. With use_ai, the AI cuts by meaning
    first (ai_split_parts); lines it could not do are cut by length (parts_text).
    Returns the ids of the lines that changed."""
    changed = set()
    wanted = [r for r in rows if (ids is None or int(r["id"]) in ids)
              and parts_text(r, r["subtitle"])[0] != r["subtitle"]]          # can be cut, and is not yet
    by_ai = {}
    if use_ai and wanted and (os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")):
        by_ai = ai_split_parts(rows, [int(r["id"]) for r in wanted], provider)
    for r in rows:
        if ids is not None and int(r["id"]) not in ids:
            continue
        if int(r["id"]) in by_ai:
            new, note = by_ai[int(r["id"])], "cut into pieces at the actor's pauses by the AI"
        else:
            new, note = parts_text(r, r["subtitle"])
        if note:
            log.info("line %s: %s", r["id"], note)
        if new != r["subtitle"]:
            if r["target_text"].strip() == r["subtitle"].strip():
                r["target_text"] = new
            r["subtitle"] = new
            changed.add(int(r["id"]))
    return changed


# ---------------------------------------------------------------- word effects (stretched / stressed words)

# When an actor draws a word out ("peeche karrrro") or hits it hard, the matching
# English word gets the same treatment: Gemini marks it in the English, ~word~ for
# stretched and *word* for stressed, and after the voice is generated that word's vowel
# is stretched (WSOLA, keeps the pitch) or the word is made louder. Off with the page's
# "word effects" switch (generate --word-effects).
STRETCH_RATIO = 1.8          # a word this many times its normal length is drawn out...
STRETCH_RATIO_END = 2.2      # ...or this many, at the end of a sentence (where everyone slows a little)
STRETCH_MIN_EXTRA = 0.15     # and at least this many seconds longer than normal
STRESS_DB = 6.0              # a word this much louder than the rest of its line is stressed
MAX_HOLD_SECONDS = 1.0       # longest a vowel is drawn out
STRESS_GAIN_DB = 4.0
_mms = None


def _aligner():
    """Meta's MMS forced aligner (torchaudio): when each word of a known text is spoken.
    Works on text in plain Latin letters, so Urdu is aligned by its Roman Urdu."""
    global _mms
    if _mms is None:
        import torch
        from torchaudio.pipelines import MMS_FA
        # On the GPU when there is one (about 10x faster than the CPU); ALIGN_DEVICE=cpu keeps it off.
        device = "cuda" if torch.cuda.is_available() and os.environ.get("ALIGN_DEVICE", "cuda") != "cpu" else "cpu"
        log.info("Loading the MMS word aligner (%s)...", "GPU" if device == "cuda" else "CPU")
        model = MMS_FA.get_model(with_star=False).eval()
        try:
            model = model.to(device)
        except Exception as e:  # noqa: BLE001  (out of GPU memory: the CPU does it)
            log.warning("MMS aligner on the GPU failed (%s): using the CPU", str(e)[:100])
            model = model.to("cpu")
        _mms = (model, MMS_FA.get_tokenizer(), MMS_FA.get_aligner())
    return _mms


def align_words(audio, sr, a, b, words):
    """(start, end) in seconds of each word within [a, b] of a 16 kHz track, or None for
    words without letters (or if alignment fails)."""
    import re
    import torch

    clean = [re.sub(r"[^a-z']", "", w.lower()).strip("'") for w in words]
    keep = [i for i, w in enumerate(clean) if w]
    out = [None] * len(words)
    if not keep:
        return out
    model, tokenizer, aligner = _aligner()
    clip = torch.from_numpy(np.ascontiguousarray(audio[int(a * sr): int(b * sr)], dtype=np.float32))[None]
    try:
        with torch.inference_mode():
            emission, _ = model(clip.to(next(model.parameters()).device))
        spans = aligner(emission[0].cpu(), tokenizer([clean[i] for i in keep]))
    except Exception as e:                       # too short for the text, odd characters...
        log.info("word alignment failed (%s)", e)
        return out
    step = clip.shape[1] / emission.shape[1] / sr
    for i, s in zip(keep, spans):
        out[i] = (a + s[0].start * step, a + s[-1].end * step)
    return out


ALIGNED = "aligned.json"   # line id -> [[word, start, end], ...]: forced-aligned times of source_text's words


def align_lines(d, rows, pairs=None):
    """Exact word times for the lines of an Urdu video, by forced alignment (MMS): the Roman Urdu
    of each word is aligned to the voice track, and each Urdu word of source_text gets its time.
    Whisper's own word times have no gaps (a word runs on until the next one starts, pauses
    included), so they cannot show where the actor paused; these can, to about 10-20 ms.
    `pairs`: line id -> [(urdu, roman), ...] in spoken order (from listening); other lines get
    word-for-word Roman Urdu from the AI. Writes aligned.json; lines that cannot be aligned are
    left out (pauses are then found as before)."""
    sr = 16000
    audio = load_mono(loud_vocals(d), sr)
    total = len(audio) / sr
    todo = [r for r in rows if r["source_text"].strip() and not in_language(r["source_text"], "en")]
    pairs = {str(k): v for k, v in (pairs or {}).items()}
    # Listening's pairs must spell out source_text exactly; else the AI writes the Roman word by word.
    for r in todo:
        pr = pairs.get(str(r["id"]))
        if pr and " ".join(u for u, _ in pr).split() != r["source_text"].split():
            pairs.pop(str(r["id"]))
    missing = [r for r in todo if str(r["id"]) not in pairs]
    if missing:
        lists = roman_word_lists([r["source_text"].split() for r in missing])
        for r, roman in zip(missing, lists):
            if roman:
                pairs[str(r["id"])] = list(zip(r["source_text"].split(), roman))
    starts = sorted(r["start"] for r in rows)
    out, failed = {}, []
    log.info("Timing every word by forced alignment (%d lines)...", len(todo))
    for r in todo:
        pr = pairs.get(str(r["id"]))
        if not pr:
            failed.append(r["id"])
            continue
        later = [s for s in starts if s > r["start"] + 0.01]
        a = max(0.0, r["start"] - 0.1)
        b = min(total, r["end"] + 0.3, (later[0] + 0.05) if later else total)
        times = align_words(audio, sr, a, b, [ro for _, ro in pr])
        if not any(times):
            failed.append(r["id"])
            continue
        # A word without letters (a number) gets the time between its neighbours.
        for k, t in enumerate(times):
            if t is None:
                prev = next((times[j][1] for j in range(k - 1, -1, -1) if times[j]), a)
                nxt = next((times[j][0] for j in range(k + 1, len(times)) if times[j]), b)
                times[k] = (prev, max(prev, nxt))
        words = []
        for (u, _), (s, e) in zip(pr, times):
            tokens = u.split()
            sizes = [max(syllables(t), 1) for t in tokens]
            at = s
            for t, size in zip(tokens, sizes):            # a pair of several Urdu words: shared by length
                span = (e - s) * size / sum(sizes)
                words.append([t, round(at, 2), round(at + span, 2)])
                at += span
        out[str(r["id"])] = words
    write_json(d / ALIGNED, out)
    log.info("Word times found for %d of %d lines%s", len(out), len(todo),
             f" (not for {', '.join(map(str, failed))})" if failed else "")
    return out


def _sounds(word):
    """Rough number of sounds in a Roman Urdu word: its letters, doubled letters once."""
    import re
    w = re.sub(r"[^a-z]", "", word.lower())
    return max(1, len(re.sub(r"(.)\1+", r"\1", w)))


def find_effects(d, rows):
    """Fill `effects` for the lines of an Urdu video: words the actor stretched or
    stressed, as [{"word", "kind": "stretch"|"stress", "ratio", "extra"}]. Needs `roman`."""
    sr = 16000
    audio = load_mono(loud_vocals(d), sr)
    found = []                                   # (row, word, start, end, sounds, last, db)
    for r in rows:
        r["effects"] = []
        roman = r["roman"].split()
        if not roman or keeps_original(r) or in_language(r["source_text"], "en"):
            continue
        # Each part on its own: a long pause confuses the aligner.
        chunks = [(r["start"], r["end"], roman)]
        counts = [len(t.split()) for _, _, t in r.get("parts") or []]
        if counts and sum(counts) == len(roman):
            chunks, i = [], 0
            for (s, e, _), n in zip(r["parts"], counts):
                chunks.append((s, e, roman[i:i + n]))
                i += n
        for a, b, words in chunks:
            times = align_words(audio, sr, a, b, words)
            voice = voiced(audio, sr, a, b)
            timed = [(w, t) for w, t in zip(words, times) if t]
            for j, (w, (s, e)) in enumerate(timed):
                last = j == len(timed) - 1
                if last and voice:
                    e = max(e, voice[1])         # voice trailing on belongs to the last word
                seg = audio[int(s * sr): int(e * sr)]
                db = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9) if len(seg) else -99.0
                found.append((r, w, s, e, _sounds(w), last or w[-1:] in ".,?!", db))
    if not found:
        return rows
    unit = float(np.median([(e - s) / n for _, _, s, e, n, _, _ in found]))   # seconds per sound
    for r in rows:
        mine = [f for f in found if f[0] is r]
        if not mine:
            continue
        typical = float(np.median([db for *_, db in mine]))
        for _, w, s, e, n, end, db in mine:
            ratio, extra = (e - s) / (n * unit), (e - s) - n * unit
            if ratio >= (STRETCH_RATIO_END if end else STRETCH_RATIO) and extra >= STRETCH_MIN_EXTRA:
                r["effects"].append({"word": w, "kind": "stretch", "ratio": round(ratio, 1), "extra": round(extra, 2)})
            elif len(mine) >= 3 and db - typical >= STRESS_DB:
                r["effects"].append({"word": w, "kind": "stress", "db": round(db - typical, 1)})
    log.info("Stretched or stressed words: %s", "; ".join(
        f"line {r['id']}: " + ", ".join(f"{x['word']} ({x['kind']})" for x in r["effects"])
        for r in rows if r["effects"]) or "none")
    return rows


def effect_marks(text):
    """The marked words of a dub text in order: [(word, "stretch"|"stress"), ...]."""
    import re
    return [(m.group(2), "stretch" if m.group(1) == "~" else "stress")
            for m in re.finditer(r"([~*])([^~*]+?)\1", text)]


def stretch_plan(row):
    """Seconds each ~word~ of the dub line should be drawn out by, in order: the extra
    time the actor spent on the matching stretched word (0.3 s if Gemini marked more)."""
    stretched = [e["extra"] for e in row.get("effects") or [] if e["kind"] == "stretch"]
    count = sum(1 for _, kind in effect_marks(row["subtitle"]) if kind == "stretch")
    return [stretched[i] if i < len(stretched) else 0.3 for i in range(count)]


def piece_stretch(row, k):
    """stretch_plan() for part k of the line only."""
    pieces = split_parts(row["subtitle"])
    before = sum(1 for p in pieces[:k] for _, kind in effect_marks(p) if kind == "stretch")
    mine = sum(1 for _, kind in effect_marks(pieces[k]) if kind == "stretch") if k < len(pieces) else 0
    return stretch_plan(row)[before:before + mine]


def _vowel(audio, sr, s, e):
    """The longest voiced, steady stretch inside a word (its vowel), as sample indices."""
    n = max(1, int(0.01 * sr))
    seg = audio[s:e]
    k = len(seg) // n
    if k < 3:
        return s, e
    frames = seg[: k * n].reshape(k, n)
    level = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9)
    zcr = np.mean(np.abs(np.diff(np.sign(frames), axis=1)) > 0, axis=1)
    good = (level > level.max() - 15) & (zcr < 0.25)
    best, run = None, None
    for i, g in enumerate(good):
        if g:
            run = i if run is None else run
            if best is None or i - run > best[1] - best[0]:
                best = (run, i)
        else:
            run = None
    if best is None or best[1] - best[0] < 2:
        mid, quarter = (s + e) // 2, (e - s) // 4
        return mid - quarter, mid + quarter
    return s + best[0] * n, s + (best[1] + 1) * n


def _lengthen(audio, sr, vs, ve, extra):
    """Hold the vowel in audio[vs:ve] for `extra` more seconds, like a person drawing a
    word out ("baaack"): two pitch periods from the middle of the vowel are repeated with
    overlapping windows, which keeps the voice's pitch and tone. Works on vowels too short
    for ordinary time-stretching. Returns the longer audio."""
    seg = audio[vs:ve].astype(np.float64)
    lo, hi = int(sr / 400), int(sr / 70)                  # pitch periods of 70-400 Hz voices
    if len(seg) < 2 * hi:
        mid = (vs + ve) // 2
        seg = audio[max(0, mid - hi): mid + hi].astype(np.float64)
    seg = seg - seg.mean()
    corr = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
    period = lo + int(np.argmax(corr[lo:hi])) if len(corr) > hi else int(sr / 150)
    center = (vs + ve) // 2
    if center - period < 0 or center + period > len(audio):
        return audio
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(2 * period) / (2 * period))   # periodic Hann
    grain = audio[center - period: center + period] * window
    length = max(period, int(round(extra * sr / period)) * period)   # whole periods: the joins line up
    held = np.zeros(length + 2 * period, dtype=np.float64)
    for k in range(0, length + period, period):
        held[k:k + 2 * period] += grain[: len(held) - k]
    held = held[period: period + length].astype(np.float32)
    fade = period // 2
    if fade:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        held[:fade] = held[:fade] * ramp + audio[center:center + fade] * (1 - ramp)
        held[-fade:] = held[-fade:] * ramp[::-1] + audio[center - fade:center] * (1 - ramp[::-1])
    return np.concatenate([audio[:center], held, audio[center:]]).astype(np.float32)


def _wsola(audio, factor):
    """Stretch audio `factor` times longer without changing its pitch."""
    from audiotsm import wsola
    from audiotsm.io.array import ArrayReader, ArrayWriter

    writer = ArrayWriter(channels=1)
    wsola(channels=1, speed=1.0 / factor).run(ArrayReader(audio[None, :].astype(np.float32)), writer)
    return writer.data[0].astype(np.float32)


def _splice(audio, s, e, new, fade):
    """Replace audio[s:e] with `new`, cross-fading the joins."""
    fade = min(fade, (e - s) // 2, len(new) // 2)
    if fade > 0:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        new = new.copy()
        new[:fade] = new[:fade] * ramp + audio[s:s + fade] * (1 - ramp)
        new[-fade:] = new[-fade:] * ramp[::-1] + audio[e - fade:e] * (1 - ramp[::-1])
    return np.concatenate([audio[:s], new, audio[e:]])


def apply_effects(wav, sr, text, extras):
    """Stretch each ~word~ of `text` in `wav` by its planned seconds and make each *word*
    louder. The words are found by aligning the text to the audio. Returns (wav, notes)."""
    import librosa

    marks = effect_marks(text)
    if not marks:
        return wav, []
    words = plain(text).split()
    audio16 = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=16000)
    times = align_words(audio16, 16000, 0.0, len(audio16) / 16000, words)
    # Which word of the plain text each mark is (the marked words in order), with the
    # seconds to add for each stretched one.
    marked, w, extras = [], 0, list(extras)
    for word, kind in marks:
        target = plain(word).lower().strip(".,?!").split()
        while target and w < len(words) and words[w].lower().strip(".,?!") != target[0]:
            w += 1
        if w < len(words):
            marked.append((w, kind, (extras.pop(0) if extras else 0.3) if kind == "stretch" else 0.0))
            w += 1
    notes, fade = [], int(0.01 * sr)
    for idx, kind, extra in reversed(marked):    # from the end, so earlier positions stay valid
        if not times[idx]:
            continue
        s, e = int(times[idx][0] * sr), int(times[idx][1] * sr)
        if kind == "stress":
            new = np.clip(wav[s:e] * 10 ** (STRESS_GAIN_DB / 20), -0.99, 0.99)
            wav = _splice(wav, s, e, new, int(0.015 * sr))
            notes.append(f"stressed '{words[idx]}'")
        else:
            vs, ve = _vowel(wav, sr, s, e)
            extra = min(extra, MAX_HOLD_SECONDS)
            before = len(wav)
            wav = _lengthen(wav, sr, vs, ve, extra)
            notes.append(f"drew out '{words[idx]}' by {(len(wav) - before) / sr:.2f}s")
    return wav, notes[::-1]


def cmd_effects(args):
    """After synth: apply the word effects to the lines just generated (--only, or all)."""
    d = work_dir(args.name)
    rows = read_lines(d)
    wanted = {x for x in args.only.split(",")} if args.only else None
    raw_dir = d / "lines_raw"
    raw_dir.mkdir(exist_ok=True)
    for r in rows:
        line, raw = d / "lines" / f"line_{r['id']}.wav", raw_dir / f"line_{r['id']}.wav"
        if (wanted is not None and str(r["id"]) not in wanted) or not line.exists() or raw.exists():
            continue                              # not generated now, or already done
        pieces = split_parts(r["subtitle"])
        if not any(effect_marks(p) for p in pieces):
            continue
        wav, sr = sf.read(line, dtype="float32")
        os.replace(line, raw)                     # keep the plain take; synth removes it on a new take
        try:
            parts = r.get("parts") or []
            notes = []
            if len(parts) > 1 and len(pieces) == len(parts):
                # Effects inside one part: work on that part's stretch of the line only.
                bounds = [int(max(0.0, p[0] - r["start"]) * sr) for p in parts] + [len(wav)]
                out = []
                for k, piece in enumerate(pieces):
                    chunk = wav[bounds[k]:bounds[k + 1]]
                    new, n = apply_effects(chunk, sr, piece, piece_stretch(r, k))
                    # The next part must still start where the actor's did: take the added
                    # time back out of the silence that follows this part.
                    excess = len(new) - len(chunk)
                    if excess > 0 and k + 1 < len(pieces):
                        loud = np.nonzero(np.abs(new) > np.abs(new).max() * 0.01)[0]
                        spare = len(new) - (loud[-1] + int(0.05 * sr)) if len(loud) else 0
                        new = new[: len(new) - min(excess, max(spare, 0))]
                    out.append(new)
                    notes += n
                wav = np.concatenate(out)
            else:
                text = " ".join(pieces)
                wav, notes = apply_effects(wav, sr, text, stretch_plan(r))
        except Exception as e:
            log.warning("line %s: word effects failed (%s); keeping the plain take", r["id"], e)
            os.replace(raw, line)
            continue
        sf.write(line, wav, sr)
        log.info("Word effects on line %s: %s", r["id"], ", ".join(notes) or "word not found")


def cmd_import_subs(args):
    """Use your own subtitle file instead of transcribing.

    English video (--source en): Urdu (or Hindi) subtitles of what to say; each cue
    becomes one dubbed line with the cue's timing, no machine translation.
    Urdu video (--source ur): a transcript of the dialogue in Urdu or Hindi script, e.g.
    from ElevenLabs; it becomes `source_text`, split per speaker, and the translate
    stage writes the English."""
    d = work_dir(args.name)
    raw = Path(args.file).read_bytes()
    for encoding in ("utf-8-sig", "utf-16", "cp1256"):          # cp1256 = older Arabic/Urdu Windows files
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        sys.exit("Could not read the subtitle file. Save it as UTF-8 and try again.")

    cues = parse_subtitles(text)
    if not cues:
        sys.exit("No subtitles found. Upload an .srt or .vtt file with timings.")
    joined = " ".join(c[2] for c in cues)
    if not (is_urdu_script(joined) or is_devanagari(joined)):
        sys.exit("These subtitles are not in Urdu or Hindi script. Upload Urdu (اردو) or Hindi (हिन्दी) subtitles.")

    if args.source == "ur":
        sr = 16000
        turns = read_json(d / "voices.json", {}).get("turns", [])     # from the diarize stage, if it ran
        lines = subtitle_lines(parse_cues(text), load_mono(loud_vocals(d), sr), sr, turns)
        rows = [{"id": i + 1, **l, "target_text": "", "subtitle": ""} for i, l in enumerate(lines)]
        (d / ALIGNED).unlink(missing_ok=True)
        try:
            align_lines(d, rows)
        except Exception as e:  # noqa: BLE001  (pauses are then found as before)
            log.warning("Timing the words failed (%s): pauses are found from the voices instead", e)
        find_parts(d, rows)
        write_lines(d, rows)
        speakers = sorted({r["speaker"] for r in rows if r["speaker"]})
        log.info("Imported %d spoken lines from %d subtitles in %s%s", len(rows), len(cues), args.file,
                 f" (speakers: {', '.join(speakers)})" if speakers else "")
        return

    rows = [{"id": i + 1, "start": round(a, 2), "end": round(b, 2), "speaker": "", "source_text": "",
             "target_text": "", "subtitle": t} for i, (a, b, t) in enumerate(cues)]
    write_lines(d, rows)
    log.info("Imported %d subtitle lines from %s", len(rows), args.file)


# ---------------------------------------------------------------- synth

def clip_window(r):
    return int(max(0, r["start"] - 0.05) * MIX_SR), int((r["end"] + 0.05) * MIX_SR)


def clip_clarity(r, vocals, background):
    """Voice-to-background ratio (dB) of a line: high means a clean clip to clone from."""
    a, b = clip_window(r)
    return 20 * np.log10((rms(vocals[a:b]) + 1e-6) / (rms(background[a:b]) + 1e-6))


def clip_seconds(r):
    a, b = clip_window(r)
    return (b - a) / MIX_SR


def speaker_profile(rows, speaker, vocals, background):
    """The speaker's cleanest lines, up to PROFILE_SECONDS. The same clips are used
    for every line of that speaker, so the voice stays the same through the video."""
    cands = [r for r in rows if r["speaker"].strip() == speaker and r["end"] - r["start"] >= 1.0
             and not keeps_original(r)]           # never from lines left out of the dub (game voices)
    cands.sort(key=lambda r: clip_clarity(r, vocals, background), reverse=True)
    picked, total = [], 0.0
    for r in cands:
        if total + clip_seconds(r) <= PROFILE_SECONDS:
            picked.append(r)
            total += clip_seconds(r)
    if not picked and cands:
        picked = [min(cands, key=clip_seconds)]   # only long lines: take the shortest one
    return sorted(picked, key=lambda r: r["start"])


def reference_clips(rows, row, vocals, background, d, profiles):
    """Voice reference for one line: the speaker's fixed profile (identity, the same
    for all their lines) followed by the line's own clip (this moment's emotion and
    energy; last, so it shapes how the new line is spoken). Lines without a speaker
    tag use only their own clip. `profiles` caches each speaker's profile."""
    ref_dir = d / "refs"
    ref_dir.mkdir(exist_ok=True)

    def write(r):
        a, b = clip_window(r)
        p = ref_dir / f"line_{r['id']}.wav"
        # Soft or whispered clips are raised to normal level: cloning from a very
        # quiet reference gives a weak, mumbled voice.
        sf.write(p, louder(vocals[a:b]), MIX_SR)
        return p

    speaker = row["speaker"].strip()
    if not speaker:
        ref_rows = [row]
    else:
        if speaker not in profiles:
            profiles[speaker] = speaker_profile(rows, speaker, vocals, background)
        ref_rows = list(profiles[speaker])
        room = MAX_REF_SECONDS - sum(clip_seconds(r) for r in ref_rows)
        # Add the line's own clip if it fits whole (a clip cut mid-sentence no longer
        # matches its transcript); long lines then use just the profile.
        if row not in ref_rows and clip_seconds(row) <= room:
            ref_rows.append(row)
    return [write(r) for r in ref_rows], ref_rows


# A take asked to fill more time than its words need often ends in a soft held sound or
# breath ("all checks done" + 0.45 s of "aaa" at -34 dB). Sound this far below the take's
# speech level at either end is cut off; a short margin and fade keep soft word endings.
EDGE_DB = 28          # dB below the speech level (loud frames) that counts as not speech
EDGE_KEEP_END = 0.06  # seconds kept after the last speech frame (fades out)
EDGE_KEEP_START = 0.03


def trim_edges(audio, sr, head=True):
    """The take without the quiet sound before its first word (unless head=False) and after its last."""
    audio = np.asarray(audio, dtype=np.float32)
    hop = max(1, int(0.01 * sr))
    n = len(audio) // hop
    if n < 5:
        return audio
    levels = np.sqrt(np.mean(audio[: n * hop].reshape(n, hop) ** 2, axis=1))
    peak = np.percentile(levels, 95)
    if peak <= 0:
        return audio
    loud = np.nonzero(levels > peak * 10 ** (-EDGE_DB / 20))[0]
    if not len(loud):
        return audio
    a = max(0, loud[0] * hop - int(EDGE_KEEP_START * sr)) if head else 0
    b = min(len(audio), (loud[-1] + 1) * hop + int(EDGE_KEEP_END * sr))
    out = audio[a:b].copy()
    fade_in, fade_out = min(len(out), int(0.01 * sr)), min(len(out), int(EDGE_KEEP_END * sr))
    if a > 0 and fade_in:
        out[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if b < len(audio) and fade_out:
        out[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    return out


def fit_to_slot(audio, slot, sr=XTTS_SR, max_speedup=MAX_SPEEDUP):
    """Trim edge silence and soft held sounds, then speed up (never slow down) to fit the time slot."""
    import librosa

    audio, _ = librosa.effects.trim(audio, top_db=35)
    audio = trim_edges(audio, sr)
    dur = len(audio) / sr
    if dur <= slot or slot <= 0 or max_speedup <= 1.0:
        return audio, 1.0
    rate = min(dur / slot, max_speedup)
    # ffmpeg atempo keeps pitch and sounds better than a plain phase vocoder.
    tmp_in, tmp_out = WORK_DIR / "_stretch_in.wav", WORK_DIR / "_stretch_out.wav"
    sf.write(tmp_in, audio, sr)
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp_in, "-filter:a", f"atempo={rate:.3f}", tmp_out])
    stretched, _ = sf.read(tmp_out)
    return stretched.astype(np.float32), rate


def slow_to(audio, seconds, sr, min_rate=None):
    """Slow speech down (keeping its pitch) toward `seconds` long, to at most LIP_SLOWDOWN of its speed."""
    dur = len(audio) / sr
    rate = max(dur / seconds, min_rate or LIP_SLOWDOWN) if seconds > 0 else 1.0
    if rate >= 0.99:
        return audio
    tmp_in, tmp_out = WORK_DIR / "_slow_in.wav", WORK_DIR / "_slow_out.wav"
    sf.write(tmp_in, audio, sr)
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp_in, "-filter:a", f"atempo={rate:.3f}", tmp_out])
    slowed, _ = sf.read(tmp_out)
    return slowed.astype(np.float32)


HINDI_DIGITS = ["शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ"]


def spell_numbers(text, language):
    """XTTS expands digits with num2words, which has no Hindi and crashes. Spell
    them out first: whole words up to 10, digit by digit above that."""
    import re

    if language != "hi":
        return text
    text = text.translate(str.maketrans("०१२३४५६७८९", "0123456789"))

    def words(m):
        n = m.group(0)
        if int(n) == 10:
            return "दस"
        return " ".join(HINDI_DIGITS[int(c)] for c in n) if len(n) > 1 else HINDI_DIGITS[int(n)]
    return re.sub(r"\d+", words, text)


class XttsVoice:
    """XTTS-v2: reads Hindustani only from Devanagari (`target_text`), language hi.
    It cannot be told how long to speak, so lines are sped up afterwards if needed."""
    sr = XTTS_SR
    exact_length = False

    def __init__(self, language="hi"):
        self.language = language
        import torch
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts

        log.info("Loading XTTS-v2...")
        config = XttsConfig()
        config.load_json(str(XTTS_DIR / "config.json"))
        self.model = Xtts.init_from_config(config)
        self.model.load_checkpoint(config, checkpoint_dir=str(XTTS_DIR), eval=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(device)
        log.info("XTTS-v2 ready on %s", device)

    def text_for(self, row):
        if self.language != "hi":
            return plain(row["subtitle"] or row["target_text"])
        return spell_numbers(plain(row["target_text"]), self.language)

    def voice(self, refs, ref_rows, d):
        return self.model.get_conditioning_latents(audio_path=[str(p) for p in refs],
                                                   gpt_cond_len=6, max_ref_length=12)

    def speak(self, text, voice, duration=None):
        gpt_latent, spk_emb = voice
        out = self.model.inference(text, self.language, gpt_latent, spk_emb,
                                   temperature=0.7, top_p=0.85, enable_text_splitting=True)
        return np.asarray(out["wav"], dtype=np.float32)


class OmniVoiceVoice:
    """OmniVoice: reads Urdu script directly (the `subtitle` column), language ur,
    and can generate to an exact duration, so long lines fit without speed-up."""
    sr = 24000
    exact_length = True
    max_ref_seconds = MAX_REF_SECONDS   # the authors recommend 3-10 s references

    def __init__(self, language="ur"):
        import torch
        from omnivoice import OmniVoice

        self.language = language
        self.instruct = None        # e.g. "british accent" (set per line)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        log.info("Loading OmniVoice on %s...", device)
        self.model = OmniVoice.from_pretrained(OMNIVOICE_MODEL, device_map=device,
                                               dtype=torch.float16 if device != "cpu" else torch.float32)
        log.info("OmniVoice ready")

    def text_for(self, row):
        return (row["subtitle"] or row["target_text"]).strip()

    def voice(self, refs, ref_rows, d):
        # OmniVoice takes a single reference: join the clips, up to max_ref_seconds.
        audio, total, cut = [], 0.0, False
        for path in refs:
            a, sr = sf.read(path)
            a = a if a.ndim == 1 else a.mean(axis=1)
            keep = int((self.max_ref_seconds - total) * sr)
            cut = cut or len(a) - keep > 0.1 * sr      # ignore rounding-sized overshoots
            audio.append(a[:keep])
            total += len(audio[-1]) / sr
            # End each clip on a short pause: a clip that stops right on a word makes
            # OmniVoice finish that word (a mumble) before starting the new line.
            audio.append(np.zeros(int(REF_TAIL_SECONDS * sr), dtype=audio[-1].dtype))
            if total >= self.max_ref_seconds:
                break
        ref = d / "refs" / "omnivoice_ref.wav"
        sf.write(ref, np.concatenate(audio), sr)
        used = ref_rows[: len(audio) // 2]   # each clip is followed by its pause
        # The transcript of the reference (English). Without one (or if a clip was cut
        # mid-sentence), OmniVoice transcribes the reference with its own Whisper.
        has_text = all(r["source_text"].strip() for r in used) and not cut
        ref_text = " ".join(r["source_text"].strip() for r in used) if has_text else None
        if ref_text is None and getattr(self.model, "asr_pipeline", None) is None:
            self.model.load_asr_model()
        return self.model.create_voice_clone_prompt(ref_audio=str(ref), ref_text=ref_text)

    def voice_from_take(self, wav, text, d):
        """A voice cloned from one of its own English takes (see ENGLISH_VOICE_ROUNDS)."""
        import librosa
        wav = librosa.effects.trim(np.asarray(wav, dtype=np.float32), top_db=35)[0]
        ref = d / "refs" / "omnivoice_ref_en.wav"
        sf.write(ref, np.concatenate([wav, np.zeros(int(REF_TAIL_SECONDS * self.sr), dtype=np.float32)]), self.sr)
        return self.model.create_voice_clone_prompt(ref_audio=str(ref), ref_text=text)

    def natural_seconds(self, text, voice):
        """How long OmniVoice itself would take to say `text` in this voice."""
        tokens = self.model._estimate_target_tokens(text, voice.ref_text, voice.ref_audio_tokens.size(-1))
        return tokens / self.model.audio_tokenizer.config.frame_rate

    def speak(self, text, voice, duration=None, slowest=OMNIVOICE_SLOWEST):
        if duration:
            # Forcing a length far from the model's own pace scrambles the words
            # ("Dadda chose him over me?" stretched 1.5x came out as "Touching over me").
            try:
                natural = self.natural_seconds(text, voice)
                kept = min(max(duration, natural * OMNIVOICE_FASTEST), natural * slowest)
                if abs(kept - duration) > 0.05:
                    log.info("  OmniVoice pace: %.2fs asked, %.2fs natural -> %.2fs", duration, natural, kept)
                duration = kept
            except Exception as e:          # the estimate is a private helper: never fail a line on it
                log.warning("  could not estimate OmniVoice's pace: %r", e)
        wav = self.model.generate(text=text, language=self.language, voice_clone_prompt=voice,
                                  duration=duration, num_step=OMNIVOICE_STEPS, instruct=self.instruct)[0]
        return np.asarray(wav, dtype=np.float32)


VOICES = {"xtts": XttsVoice, "omnivoice": OmniVoiceVoice}


def save_lengthened(d, changes):
    """lengthened.json: line id -> {from, to} for lines Gemini rewrote longer to fit."""
    path = d / "lengthened.json"
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = {}
    for i, c in changes.items():
        old[str(i)] = {"from": old.get(str(i), c)["from"], "to": c["to"]}
    path.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- one take per speaker turn

# Lines made one by one each start "cold": short back-and-forth lines jump in pitch and energy
# and stop abruptly. Back-to-back lines of one speaker (a turn) are spoken in ONE take instead,
# then cut at the take's pauses into their lines; each piece still starts where the actor's
# line starts, so the dub stays in sync. Not for English (its accent and lengthening work line
# by line), lines in parts, lines with ~word~ / *word* marks, or a sound tag after the first line.
TURN_GAP = 1.0            # longest silence between two lines of one turn (s)
SENTENCE_GAP = 3.5        # ...when the first line's sentence goes on in the next (a narrator's pause)
TURN_MAX_SECONDS = 15.0   # longest turn spoken in one take (OmniVoice drifts on long text)
TURN_MAX_LINES = 6
TURN_PAUSE = 0.3          # pause the take gets between lines (s), at most the actor's own gap
TURN_MIN_SILENCE = 0.06   # shortest pause the take can be cut at (s)
TURN_OVERRUN = 0.15       # a piece may run this far (s) past its line's slot (two pieces of one take would overlap)
SENTENCE_ENDS = tuple(".!?۔؟…")


PAUSE_MARKS = tuple(",،;:—-")   # a phrase ending in one of these goes on: the voice must not drop there


def turn_member(row):
    """Whether a line may be spoken in one take with its neighbours. Lines written in parts
    (" | ") may: their parts are then cut out of the take like lines (see turn_segments)."""
    speaker = row["speaker"].strip().lower()
    text = row["subtitle"] or ""
    return speaker not in ("skip", SONG) and not keeps_original(row) and not effect_marks(text)


def ends_sentence(row):
    """Whether a dub line finishes its sentence (the next line starts a new one)."""
    return plain(row["subtitle"] or row["target_text"] or "").strip().endswith(SENTENCE_ENDS)


def speaker_turns_for(rows, todo=None):
    """Turns: lists of back-to-back lines (in time order) of one speaker, at most TURN_GAP apart,
    TURN_MAX_SECONDS (of speech, pauses counted as TURN_PAUSE) and TURN_MAX_LINES long; lines
    whose sentence goes on may be up to SENTENCE_GAP apart. Only lines in `todo` (all lines if None) are
    grouped; any other line in between ends a turn. Single lines are turns of one.
    Lines without a speaker (speaker detection did not run) are joined only while a sentence
    goes on from one line to the next: one sentence is one person, two may not be."""
    wanted = None if todo is None else {str(r["id"]) for r in todo}
    turns, current = [], []
    for r in sorted(rows, key=lambda r: (r["start"], int(r["id"]))):
        ok = (wanted is None or str(r["id"]) in wanted) and turn_member(r)
        if current and ok:
            first, last = current[0], current[-1]
            same_voice = (r["speaker"].strip() == first["speaker"].strip()
                          and (r["speaker"].strip() or not ends_sentence(last))
                          and (r.get("accent") or "").strip() == (first.get("accent") or "").strip())
            gap = TURN_GAP if ends_sentence(last) else SENTENCE_GAP
            spoken = sum(x["end"] - x["start"] for x in current + [r]) + TURN_PAUSE * len(current)
            if (same_voice and r["start"] - last["end"] <= gap
                    and spoken <= TURN_MAX_SECONDS and len(current) < TURN_MAX_LINES
                    and not (r.get("tag") or "").strip()):
                current.append(r)
                continue
        if current:
            turns.append(current)
        current = [r] if ok else []
        if not ok and (wanted is None or str(r["id"]) in wanted):
            turns.append([r])
    if current:
        turns.append(current)
    return turns


def turn_segments(turn, texts, slots, language, next_start=None):
    """The phrases a turn's single take is cut into, in order: a line spoken in one go is one
    phrase, a line written in parts (" | ", one per pause of the actor) is one phrase per part.
    Each phrase: {row, part (index or None), start, end, slot, text}. `texts`: each line's dub text
    as the voice model reads it. `next_start`: when the line after the turn starts (None: none).

    Phrases that do not end a sentence get a comma, so the voice carries on through them;
    only real sentence ends get a full stop. (Every phrase ending in a full stop made the
    voice drop at each cut, as if the sentence were over, mid-sentence.)"""
    comma, stop = (",", ".") if language == "en" else ("،", "۔")
    segs = []
    for r, text in zip(turn, texts):
        parts, pieces = r.get("parts") or [], split_parts(text)
        if len(parts) > 1 and len(pieces) == len(parts) and all(p.strip() for p in pieces):
            for k, ((p_start, p_end, _), piece) in enumerate(zip(parts, pieces)):
                limit = (parts[k + 1][0] if k + 1 < len(parts) else r["start"] + slots[r["id"]]) - 0.05
                segs.append({"row": r, "part": k, "start": p_start, "end": p_end,
                             "slot": max(limit - p_start, 0.3), "text": plain(piece).strip()})
        else:
            segs.append({"row": r, "part": None, "start": r["start"], "end": r["end"],
                         "slot": slots[r["id"]], "text": plain(text).strip()})
    for i, s in enumerate(segs):
        t = s["text"]
        if t.endswith(SENTENCE_ENDS) or t.endswith(PAUSE_MARKS):
            continue
        last = i == len(segs) - 1
        # The turn's last phrase goes on into the next line if that follows at once.
        goes_on = not last or (next_start is not None and next_start - s["end"] <= SENTENCE_GAP)
        s["text"] = t + (comma if goes_on else stop)
    return segs


# Bumped when what goes into one take changes, so Generate redoes those lines once.
# 2: English dubs too, lines in parts, sentences carried on with commas, lines without speakers.
TURNS_VERSION = 2


def one_take_ids(rows, todo=None):
    """Ids of the lines that "one take per speaker turn" speaks together with other lines or
    parts (cmd_synth --turns): what Generate must redo when that switch or TURNS_VERSION changes."""
    slots = line_slots(rows)
    ids = set()
    for turn in speaker_turns_for(rows, todo):
        if all(turn_member(r) for r in turn) and len(turn_segments(
                turn, [r["subtitle"] or r["target_text"] for r in turn], slots, "en")) > 1:
            ids |= {int(r["id"]) for r in turn}
    return ids


TURN_SNAP = 0.3         # a cut moves at most this far (s) to land in a pause
LIP_TOLERANCE = 0.1     # a piece of a line in parts may run on this long past the actor's part
LIP_SPEEDUP = 1.15      # ...beyond it, it is sped up at most this much to stop with the lips
LIP_SHORT = 0.3         # a piece stopping this much before the actor's part ends...
LIP_SLOWDOWN = 0.87     # ...is slowed at most to this speed to go on with the lips
TURN_MATCH = 0.6          # Whisper must hear at least this much of the turn's text to place the cuts
# A take that runs one phrase into the next with no silence between them (usual when the
# phrases are short) is cut at the quietest moment between the two words instead: within
# TURN_DIP_REACH of where Whisper heard the words meet, and at least TURN_DIP_DB below the
# take's speech, so the cut never lands inside a word. Without this, most turns fell back
# to one take per phrase ("could not tell where each phrase ends").
TURN_DIP_REACH = 0.12
TURN_DIP_DB = 15
CUT_FADE = 0.01           # seconds of fade at each cut, so a cut between words does not click


def pauses(wav, sr):
    """Middle (s) of each pause of at least TURN_MIN_SILENCE inside the voiced part of a take."""
    hop = max(1, int(0.01 * sr))
    frames = len(wav) // hop
    if frames < 3:
        return []
    level = np.sqrt(np.mean(wav[: frames * hop].reshape(frames, hop) ** 2, axis=1)) + 1e-9
    loud = level > level.max() * 10 ** (-35 / 20)
    voiced = np.flatnonzero(loud)
    if len(voiced) == 0:
        return []
    out, i, off = [], int(voiced[0]), int(voiced[-1]) + 1
    while i < off:
        if loud[i]:
            i += 1
            continue
        j = i
        while j < off and not loud[j]:
            j += 1
        if (j - i) * hop / sr >= TURN_MIN_SILENCE:
            out.append((i + j) / 2 * hop / sr)
        i = j
    return out


def line_ends_heard(words, texts):
    """Where each line but the last ends in a take (s), from Whisper's words [(text, start, end)]:
    the heard text is matched to the lines' text letter by letter. None if too little matches."""
    import difflib
    heard, owner = "", []
    for k, (w, _, _) in enumerate(words):
        t = check_text(w)
        heard += t
        owner += [k] * len(t)
    lines = [check_text(t) for t in texts]
    want = "".join(lines)
    if not heard or not want:
        return None
    m = difflib.SequenceMatcher(None, heard, want, autojunk=False)
    if sum(x.size for x in m.get_matching_blocks()) / len(want) < TURN_MATCH:
        return None
    blocks = [x for x in m.get_matching_blocks() if x.size]
    ends, at = [], 0
    for line in lines[:-1]:
        at += len(line)                                  # first letter of the next line
        h = None
        for x in blocks:
            if x.b <= at < x.b + x.size:
                h = x.a + (at - x.b)
                break
            if x.b > at:
                h = x.a
                break
        if h is None or h >= len(owner):
            return None
        k = owner[h]
        if k == 0:
            return None
        ends.append((words[k - 1][2] + words[k][1]) / 2)
    return ends


def quiet_dip(wav, sr, t):
    """The quietest moment (s) within TURN_DIP_REACH of t, if it is a real dip between words
    (TURN_DIP_DB below the take's speech); else None."""
    hop = max(1, int(0.01 * sr))
    frames = len(wav) // hop
    if frames < 3:
        return None
    level = np.sqrt(np.mean(wav[: frames * hop].reshape(frames, hop) ** 2, axis=1)) + 1e-9
    speech = np.percentile(level, 90)
    lo, hi = max(1, int((t - TURN_DIP_REACH) * sr / hop)), min(frames - 1, int((t + TURN_DIP_REACH) * sr / hop) + 1)
    if hi <= lo:
        return None
    i = lo + int(np.argmin(level[lo:hi]))
    return (i + 0.5) * hop / sr if level[i] < speech * 10 ** (-TURN_DIP_DB / 20) else None


def split_take(wav, sr, ends, why=None):
    """Cut a take at `ends` (s), each moved to the nearest pause within TURN_SNAP, else to the
    quietest moment between the two words (quiet_dip). None when a cut has neither (it would
    land inside a word) or the pieces come out of order; `why` (a list) then gets the reason."""
    gaps = pauses(wav, sr)
    cuts = []
    for k, t in enumerate(ends):
        near = [g for g in gaps if abs(g - t) <= TURN_SNAP and (not cuts or g > cuts[-1] + 0.15)]
        cut = min(near, key=lambda g: abs(g - t)) if near else quiet_dip(wav, sr, t)
        if cut is None or (cuts and cut <= cuts[-1] + 0.15):
            if why is not None:
                why.append(f"no pause or quiet moment at phrase end {k + 1} ({t:.2f}s)")
            return None
        cuts.append(cut)
    bounds = [0] + [int(c * sr) for c in cuts] + [len(wav)]
    pieces = [np.array(wav[x:y], dtype=np.float32) for x, y in zip(bounds, bounds[1:])]
    fade = int(CUT_FADE * sr)
    for k, piece in enumerate(pieces):
        f = min(fade, len(piece) // 2)
        if f and k > 0:
            piece[:f] *= np.linspace(0.0, 1.0, f, dtype=np.float32)
        if f and k < len(pieces) - 1:
            piece[-f:] *= np.linspace(1.0, 0.0, f, dtype=np.float32)
    return pieces


def cmd_synth(args):
    d = work_dir(args.name)
    rows = read_lines(d)
    engine_cls = VOICES[args.engine]
    language = args.language or ("ur" if args.engine == "omnivoice" else "hi")
    text_col = "target_text" if language == "hi" else "subtitle"
    todo = [r for r in rows if (r[text_col].strip() or r["target_text"].strip()) and not keeps_original(r)]
    if not todo:
        sys.exit(f"No lines with {text_col} in lines.csv. Fill it in first.")
    if args.only:
        wanted = {int(x) for x in args.only.split(",")}
        todo = [r for r in todo if int(r["id"]) in wanted]
    # Lines with pauses are spoken one piece per part of the actor. A text still in one piece
    # (an older job, an edit typed in one piece) is cut now, and saved, so the effects and check
    # stages read the same pieces.
    if exact_parts := normalize_parts(rows, ids={int(r["id"]) for r in todo}, use_ai=True):
        write_lines(d, rows)
        log.info("Cut %d line(s) into pieces at the actor's pauses: %s", len(exact_parts),
                 ", ".join(map(str, sorted(exact_parts))))

    engine = engine_cls(language)
    vocals = load_mono(loud_vocals(d), MIX_SR)
    background = load_mono(d / "background.wav", MIX_SR)
    out_dir = d / "lines"
    out_dir.mkdir(exist_ok=True)
    slots = line_slots(rows)
    rates = pace_rates(rows, language)
    profiles = {}
    # Engines that speak to an exact length already do the speed-up themselves (it sounds
    # better than stretching audio); allow only a small correction for their inaccuracy.
    max_stretch = 1.05 if engine.exact_length else MAX_SPEEDUP

    def voiced_seconds(wav):
        import librosa
        return len(librosa.effects.trim(wav, top_db=35)[0]) / engine.sr

    listener = {}

    def says(wav, text, tagged=False):
        """How well a take says its text (0-1), heard by Whisper. OmniVoice sometimes
        garbles a line ("Dadda chose him over me?" came out as "It's what I told you."),
        or says extra words from the actor's clip ("main gaari chalaon ga" before the line):
        a take with voice well before its first word or after its last scores low."""
        import difflib
        import re
        import librosa
        if "model" not in listener:
            log.info("Loading Whisper to listen to each take...")
            listener["model"] = whisper_model(WHISPER_MODEL, WHISPER_LISTEN_DEVICE)
        audio = librosa.resample(wav.astype(np.float32), orig_sr=engine.sr, target_sr=16000)
        segments = listener["model"].transcribe(audio, language="en", beam_size=5, word_timestamps=True)[0]
        words = [w for s in segments for w in s.words]
        heard = "".join(w.word for w in words).strip()
        norm = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())
        score = difflib.SequenceMatcher(None, norm(heard), norm(text)).ratio()
        if words:
            _, (on, off) = librosa.effects.trim(wav, top_db=35)
            before = words[0].start - on / engine.sr          # a [sound] tag is meant to come first
            after = off / engine.sr - words[-1].end
            if (before > EXTRA_SOUND_SECONDS and not tagged) or after > EXTRA_SOUND_AFTER:
                heard = f"{heard} (+ {before:.1f}s of other voice before, {after:.1f}s after)"
                score = min(score, TAKE_MATCH - 0.1)
        if len(norm(heard)) > EXTRA_TEXT_SHARE * len(norm(text)) + 5:
            score = min(score, TAKE_MATCH - 0.1)                # extra words
        return score, heard

    def take(text, voice, target, fill=True):
        """The best take of a line. Each try makes args.takes takes and keeps the one
        closest to the target length. OmniVoice now and then returns near silence or
        garbled words: an English line is then heard back with Whisper and tried again
        (up to TAKE_RETRIES more times), keeping the take that says its text best."""
        import re
        words = re.sub(r"\[[^\]]*\]", " ", text).strip()        # without a sound tag
        listen = engine.exact_length and language == "en" and syllables(words) > SHORT_CHECK_SYLLABLES
        best, best_score = None, -1.0
        for attempt in range(1 + (TAKE_RETRIES if engine.exact_length else 0)):
            pick = None
            for _ in range(args.takes):
                wav = engine.speak(text, voice, duration=target if engine.exact_length else None)
                if pick is None or abs(voiced_seconds(wav) - target) < abs(voiced_seconds(pick) - target):
                    pick = wav
            if not engine.exact_length:
                return pick
            if voiced_seconds(pick) < 0.5 * target:
                score, heard = 0.0, "(almost silent)"
            elif listen:
                score, heard = says(pick, words, tagged=words != text.strip())
            else:
                score, heard = 1.0, ""
            if score > best_score:
                best, best_score = pick, score
            if score >= TAKE_MATCH:
                break
            log.warning("  try %d of '%s' sounded like %r (%.0f%% match): trying again",
                        attempt + 1, words, heard, score * 100)
        if fill and engine.exact_length and best is not None and best_score >= TAKE_MATCH:
            best = fill_pace(text, words, voice, target, best, listen)
        return best

    lengthened = {}

    def lengthen(row, text, tag, voice, target, wav):
        """A take that ends well before the actor: OmniVoice speaks faster than the actor,
        and slowing it down far makes it garble or repeat the actor's clip. Instead Gemini
        writes the same line with the syllables that are missing at OmniVoice's own pace,
        and that is spoken. The new line goes into the box (lines.csv)."""
        import math
        got = voiced_seconds(wav)
        if got <= 0 or got >= PACE_FILL_SHORT * target:
            return wav, text
        n = syllables(plain(text))
        want = n * target / got                     # syllables at this voice's own pace
        lo, hi = math.ceil(want * 0.95), max(math.ceil(want * 0.95), math.floor(want * 1.05))
        try:
            fit = fit_lines(rows, {int(row["id"]): text}, LENGTHEN_NOTE, source="ur", target="en",
                            ranges={int(row["id"]): (lo, hi)}).get(int(row["id"]))
        except Exception as e:                      # no Gemini (offline, quota): slow it down instead
            log.warning("  lengthen: Gemini unavailable (%r): slowing the take instead", e)
            fit = None
        if not fit or plain(fit["text"]).strip() == plain(text).strip() or "|" in fit["text"]:
            return fill_pace(tag + plain(text), plain(text), voice, target, wav, True), text
        log.info("  lengthen: %.2fs of %.2fs (%d syllables) -> %r (%d syllables)",
                 got, target, n, fit["text"], fit["syllables"])
        longer = take(tag + plain(fit["text"]), voice, target)
        now = voiced_seconds(longer)
        if abs(now - target) >= abs(got - target) or now > target * 1.05:
            log.info("  lengthen: the longer line gave %.2fs: kept the first", now)
            return fill_pace(tag + plain(text), plain(text), voice, target, wav, True), text
        return longer, fit["text"]

    def fill_pace(text, words, voice, target, wav, listen):
        """OmniVoice's length includes silence at the edges, which is trimmed off, so a take
        often speaks for less time than the actor (lips still moving after the dub ends).
        A take that falls short is asked again for longer, by the missing share."""
        got = voiced_seconds(wav)
        if got <= 0 or got >= PACE_FILL_SHORT * target:
            return wav
        ask = target * min(target / got, PACE_FILL_MAX)
        longer = engine.speak(text, voice, duration=ask, slowest=PACE_FILL_SLOWEST)
        now = voiced_seconds(longer)
        if abs(now - target) >= abs(got - target) or now > target * 1.05:
            log.info("  pace: %.2fs of %.2fs, a longer take gave %.2fs: kept the first", got, target, now)
        elif listen and (heard := says(longer, words, tagged=words != text.strip()))[0] < TAKE_MATCH:
            log.info("  pace: longer take sounded like %r: kept the first", heard[1])
        else:
            log.info("  pace: %.2fs -> %.2fs (actor %.2fs)", got, now, target)
            wav, got = longer, now
        return slow_to(wav, got, target)

    def slow_to(wav, got, target):
        """Gently slow a take that still ends before the actor (pitch kept)."""
        if got >= PACE_FILL_SHORT * target:
            return wav
        rate = max(got / target, 1 / PACE_SLOWDOWN_MAX)
        tmp_in, tmp_out = WORK_DIR / "_slow_in.wav", WORK_DIR / "_slow_out.wav"
        sf.write(tmp_in, wav, engine.sr)
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp_in, "-filter:a", f"atempo={rate:.3f}", tmp_out])
        slowed, _ = sf.read(tmp_out)
        log.info("  pace: slowed x%.2f -> %.2fs (actor %.2fs)", 1 / rate, got / rate, target)
        return slowed.astype(np.float32)

    english_voices = {}     # (speaker, accent) -> their last clear-English voice (for short lines)

    def english_voice(row, text, voice):
        """Clear English: the line said in the actor's voice, then said again cloned from
        that English take (ENGLISH_VOICE_ROUNDS times). The voice stays his, the Urdu
        accent of his clip fades. Short lines borrow the speaker's last clear voice."""
        import re
        words = plain(re.sub(r"\[[^\]]*\]", " ", text)).strip()
        speaker = (row["speaker"].strip(), engine.instruct) if row["speaker"].strip() else ""
        start, rounds = voice, 0
        for n in range(ENGLISH_VOICE_ROUNDS):
            wav, score = None, 0.0
            for _ in range(2):
                wav = engine.speak(words, voice)
                secs = voiced_seconds(wav)
                if secs < ENGLISH_VOICE_MIN_SECONDS or secs > ENGLISH_VOICE_MAX_SECONDS:
                    break
                score, heard = says(wav, words)
                if score >= TAKE_MATCH:
                    break
            if score < TAKE_MATCH:
                if speaker and speaker in english_voices:
                    log.info("  clear English: line too short to clone from: using %s's last clear voice", speaker[0])
                    return english_voices[speaker]
                if n == 0:
                    log.info("  clear English: no usable take (%.1fs): kept the actor's clip", voiced_seconds(wav))
                    return start
                break                     # keep the voice of the rounds so far
            voice = engine.voice_from_take(wav, words, d)
            rounds += 1
        if speaker:
            english_voices[speaker] = voice
        log.info("  clear English%s: voice from its own English take (%d rounds)",
                 f" ({engine.instruct})" if engine.instruct else "", rounds)
        return voice

    def cut_turn(wav, texts, why):
        """A turn's take cut into its lines where Whisper hears each line end; None if unsure
        (the reason goes into the list `why`)."""
        import librosa
        if "model" not in listener:
            log.info("Loading Whisper to find where each line ends in a turn's take...")
            listener["model"] = whisper_model(WHISPER_MODEL, WHISPER_LISTEN_DEVICE)
        audio = librosa.resample(wav.astype(np.float32), orig_sr=engine.sr, target_sr=16000)
        segments = listener["model"].transcribe(audio, language=language, beam_size=5, word_timestamps=True)[0]
        words = [(w.word, w.start, w.end) for seg in segments for w in seg.words]
        ends = line_ends_heard(words, texts)
        if ends is None:
            why.append("Whisper heard too little of the take: " + repr("".join(w for w, _, _ in words).strip()))
            return None
        return split_take(wav, engine.sr, ends, why)

    def line_voice(row, text, voice):
        """English dubs: the line's accent (its own, else the job's) as OmniVoice's instruct,
        and unless it is the actor's own, a clear-English voice (english_voice)."""
        if language == "en" and hasattr(engine, "voice_from_take"):
            accent = row.get("accent") or args.accent
            accent = "clear" if accent == "english" else accent      # the option's first name
            engine.instruct = f"{accent} accent" if accent in ACCENT_HINTS else None
            if accent != "actor":
                voice = english_voice(row, text, voice)
        return voice

    starts = sorted(r["start"] for r in rows)

    def next_line_start(row):
        later = [s for s in starts if s > row["start"]]
        return later[0] if later else None

    def say_turn(turn):
        """One take for a turn of back-to-back lines (or one line written in parts), cut back
        into its lines and parts, so the voice carries a sentence through instead of starting
        and stopping at every cut. False (and nothing written) when the take cannot be cut
        cleanly: the lines are then made one by one."""
        ids = "-".join(str(r["id"]) for r in (turn[0], turn[-1]))
        segs = turn_segments(turn, [engine.text_for(r) for r in turn], slots, language,
                             next_line_start(turn[-1]))
        texts = [s["text"] for s in segs]
        tag = f"[{turn[0]['tag']}] " if turn[0].get("tag") in SOUND_TAGS else ""
        target = sum(target_seconds({**s["row"], "start": s["start"], "end": s["end"], "parts": []},
                                    s["text"], s["slot"], rates[s["row"]["id"]])[0] for s in segs)
        target += sum(min(max(b["start"] - a["end"], 0.0), TURN_PAUSE) for a, b in zip(segs, segs[1:]))
        target += TAG_SECONDS if tag else 0.0
        try:
            refs, ref_rows = reference_clips(rows, turn[0], vocals, background, d, profiles)
            voice = line_voice(turn[0], plain(engine.text_for(turn[0])), engine.voice(refs, ref_rows, d))
            wav = take(tag + " ".join(texts), voice, target)
            why = []
            pieces = cut_turn(wav, texts, why)
            if pieces is None:
                log.info("turn: lines %s [%s]: could not tell where each phrase ends (%s): line by line instead",
                         ids, turn[0]["speaker"], "; ".join(why) or "?")
                return False
            fitted = []
            for r in turn:
                mine = [(s, p) for s, p in zip(segs, pieces) if s["row"] is r]
                if mine[0][0]["part"] is None:
                    piece, _ = fit_to_slot(mine[0][1], slots[r["id"]], engine.sr, max_stretch)
                else:
                    # A line in parts: each part starts where the actor's part started.
                    placed, cursor = [], 0
                    for s, p in mine:
                        p, _ = fit_to_slot(p, s["slot"], engine.sr, max_stretch)
                        # The take keeps one pace, the actor does not: a piece running on past where
                        # the actor's lips stop is sped up a little to stop with them, and one that
                        # stops well before them is slowed a little to go on with them. (Lines made
                        # one by one need neither: each piece is made at its own part's length.)
                        actor = s["end"] - s["start"]
                        if len(p) / engine.sr > actor + LIP_TOLERANCE:
                            p, _ = fit_to_slot(p, actor + LIP_TOLERANCE, engine.sr, max(max_stretch, LIP_SPEEDUP))
                        elif len(p) / engine.sr < actor - LIP_SHORT:
                            p = slow_to(p, min(actor, s["slot"]), engine.sr)
                        offset = max(int((s["start"] - r["start"]) * engine.sr), cursor)
                        placed.append((offset, p))
                        cursor = offset + len(p)
                    piece = np.zeros(cursor, dtype=np.float32)
                    for offset, p in placed:
                        piece[offset:offset + len(p)] = p
                if len(piece) / engine.sr > slots[r["id"]] + TURN_OVERRUN:
                    log.info("turn: lines %s [%s]: line %s would run into the next: line by line instead",
                             ids, turn[0]["speaker"], r["id"])
                    return False
                fitted.append(piece)
        except Exception as e:  # noqa: BLE001
            log.warning("turn: lines %s failed (%r): line by line instead", ids, e)
            return False
        for r, piece in zip(turn, fitted):
            sf.write(out_dir / f"line_{r['id']}.wav", piece, engine.sr)
            (d / "lines_raw" / f"line_{r['id']}.wav").unlink(missing_ok=True)
        log.info("turn: lines %s [%s] in one take (%.1fs), cut at %d pause(s): %s | %s", ids,
                 turn[0]["speaker"] or "-", len(wav) / engine.sr, len(segs) - 1,
                 ", ".join(f"line {r['id']} {len(p) / engine.sr:.2f}s" for r, p in zip(turn, fitted)),
                 " ".join(texts))
        return True

    if args.turns and engine.exact_length:
        if not any(r["speaker"].strip() for r in todo):
            log.info("No speakers found: only lines that carry one sentence on are spoken in one take")
        done = set()
        for turn in speaker_turns_for(rows, todo):
            if not all(turn_member(r) for r in turn):    # e.g. word effects: made on its own
                continue
            phrases = len(turn_segments(turn, [engine.text_for(r) for r in turn], slots, language))
            if phrases > 1 and say_turn(turn):
                done |= {r["id"] for r in turn}
        todo = [r for r in todo if r["id"] not in done]

    for row in todo:
        # A line may run into the silence after it, but not into the next line.
        slot = slots[row["id"]]
        text = engine.text_for(row)
        # The line's sound ([laughter], [sigh]...) goes before its words. Only OmniVoice knows it.
        tag = f"[{row['tag']}] " if engine.exact_length and row.get("tag") in SOUND_TAGS else ""
        # A line written in parts ("... | ...") with one part per pause of the actor is
        # spoken part by part, each starting where the actor's part started.
        parts, pieces = row.get("parts") or [], split_parts(text)
        in_parts = engine.exact_length and len(parts) > 1 and len(pieces) == len(parts) and all(pieces)
        if not in_parts:
            text = plain(text)
        try:
            refs, ref_rows = reference_clips(rows, row, vocals, background, d, profiles)
            voice = line_voice(row, text, engine.voice(refs, ref_rows, d))
            if in_parts:
                placed, cursor = [], 0
                for k, ((p_start, p_end, _), piece) in enumerate(zip(parts, pieces)):
                    limit = (parts[k + 1][0] if k + 1 < len(parts) else row["start"] + slot) - 0.05
                    p_slot = max(limit - p_start, 0.3)
                    p_target, _ = target_seconds({**row, "start": p_start, "end": p_end, "parts": []},
                                                 plain(piece), p_slot, rates[row["id"]])
                    # Leave room for the stretched words, which the effects stage draws out.
                    extra = sum(piece_stretch(row, k)) if args.word_effects else 0.0
                    p_target = max(p_target - extra, p_target * 0.6)
                    p_target = max(p_target, min(MIN_SPOKEN_SECONDS, p_slot - extra))
                    piece_tag = tag if k == 0 else ""
                    if piece_tag:              # time for the sound, if the part has room after it
                        p_target = min(p_target + TAG_SECONDS, max(p_slot - extra, p_target))
                    wav, _ = fit_to_slot(take(piece_tag + plain(piece), voice, p_target), p_slot - extra,
                                         engine.sr, max_stretch)
                    offset = max(int((p_start - row["start"]) * engine.sr), cursor)
                    placed.append((offset, wav))
                    cursor = offset + len(wav)
                wav = np.zeros(cursor, dtype=np.float32)
                for offset, piece_wav in placed:
                    wav[offset:offset + len(piece_wav)] = piece_wav
                target, natural, rate = speaking_seconds(row), syllables(text) / rates[row["id"]], 1.0
            else:
                target, natural = target_seconds(row, plain(text), slot, rates[row["id"]])
                extra = sum(stretch_plan(row)) if args.word_effects else 0.0
                spoken = max(target - extra, target * 0.6)        # room for the stretched words
                spoken = max(spoken, min(MIN_SPOKEN_SECONDS, slot - extra))   # never a blip
                if tag:                    # time for the sound, if the line has room after it
                    spoken = min(spoken + TAG_SECONDS, max(slot - extra, spoken))
                # A line Gemini wrote (not edited by the user) may be rewritten longer.
                own = row["target_text"].strip() == row["subtitle"].strip() != ""
                can_lengthen = engine.exact_length and language == "en" and own and not args.no_lengthen
                wav = take(tag + plain(text), voice, spoken, fill=not can_lengthen)
                if can_lengthen:
                    wav, new_text = lengthen(row, row["subtitle"], tag, voice, spoken, wav)
                    if new_text != row["subtitle"]:
                        lengthened[row["id"]] = {"from": row["subtitle"], "to": new_text}
                        row["subtitle"] = row["target_text"] = new_text
                        text = engine.text_for(row)
                        write_lines(d, rows)
                        save_lengthened(d, lengthened)
                wav, rate = fit_to_slot(wav, slot - extra, engine.sr, max_stretch)
        except Exception as e:
            # One bad line should not cost the whole run; mix keeps the original voice there.
            (out_dir / f"line_{row['id']}.wav").unlink(missing_ok=True)
            log.error("line %s [%s] failed: %r -- original voice will be kept", row["id"], row["speaker"], e)
            continue
        sf.write(out_dir / f"line_{row['id']}.wav", wav, engine.sr)
        (d / "lines_raw" / f"line_{row['id']}.wav").unlink(missing_ok=True)   # a new take: effects apply afresh
        flag = "" if len(wav) / engine.sr <= slot + 0.05 else "  <-- still too long, shorten the translation"
        log.info("line %s [%s] actor %.2fs, ~%d syllables (natural %.2fs) -> target %.2fs, got %.2fs, "
                 "slot %.2fs (stretch x%.2f, voice from %d clip%s)%s%s",
                 row["id"], row["speaker"] or "-", row["end"] - row["start"], syllables(text), natural,
                 target, len(wav) / engine.sr, slot, rate, len(refs), "s" if len(refs) > 1 else "",
                 f", in {len(parts)} parts at the actor's pauses" if in_parts else "", flag)


# ---------------------------------------------------------------- check

SHORT_CHECK_SYLLABLES = 2   # lines this short are not checked: Whisper guesses on them


# Urdu letters written more than one way (Arabic forms, joined forms) and the vowel letters,
# so the check compares what was said, not how Whisper happened to spell it.
URDU_SAME = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ة": "ہ", "ۃ": "ہ", "ۀ": "ہ",
                           "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ۓ": "ے", "ؤ": "و", "ٹ": "ٹ"})
URDU_VOWELS = set("اویےءئۓھہ")


def check_text(text):
    """A line as the check compares it: no punctuation, case, spaces, diacritics or letter
    variants."""
    import unicodedata
    text = unicodedata.normalize("NFKC", text).lower().translate(URDU_SAME)
    return "".join(c for c in text if unicodedata.category(c)[0] in "LN" and not "\u064b" <= c <= "\u065f"
                   and c != "\u0670")


def check_score(heard, expected):
    """How closely Whisper heard the line's text, 0-1: the lower of how alike the two texts are
    and how much of the line was said (a take that drops half the words must not pass). Urdu
    is also compared on its consonants only (spellings like "جائیگا" / "جائے گا" differ in the
    vowel letters), keeping the better of the two."""
    import difflib
    a, b = check_text(heard), check_text(expected)
    if not a or not b:
        return 0.0
    pairs = [(a, b)]
    if is_urdu_script(expected):
        sa, sb = "".join(c for c in a if c not in URDU_VOWELS), "".join(c for c in b if c not in URDU_VOWELS)
        if sa and sb:
            pairs.append((sa, sb))
    alike = said = 0.0
    for x, y in pairs:
        m = difflib.SequenceMatcher(None, x, y)
        alike = max(alike, m.ratio())
        said = max(said, sum(block.size for block in m.get_matching_blocks()) / len(y))
    return min(alike, said)


# Urdu script leaves out most vowels, so the check above cannot tell "chakkar" from "chikar" or
# notice a swallowed "nahi". Each Urdu line is also heard in Hindi script, which writes the vowels,
# and compared with its Roman Urdu as a loose sound key. Whisper's Hindi spelling is itself loose
# ("Feastables" -> "festibals"), so only a clear difference is flagged; the page shows what was
# heard for every line.
SOUND_FLAG = 0.75
DEVA_CONS = {"क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh",
             "ञ": "n", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d",
             "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r",
             "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h", "क़": "q", "ख़": "kh", "ग़": "gh",
             "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f", "य़": "y"}
DEVA_VOWELS = {"अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ए": "e", "ऐ": "ai", "ओ": "o",
               "औ": "au", "ऋ": "ri", "ऑ": "o", "ॲ": "e"}
DEVA_SIGNS = {"ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
              "ृ": "ri", "ॉ": "o", "ॅ": "e", "ं": "n", "ँ": "n", "ः": "h"}
SOUND_SAME = [("aa", "a"), ("ee", "i"), ("ii", "i"), ("oo", "u"), ("uu", "u"), ("w", "v"), ("q", "k"),
              ("z", "j"), ("x", "ks"), ("ph", "f"), ("ai", "e"), ("ay", "e"), ("ey", "e"), ("y", "i")]
DIGIT_WORDS = dict(zip("0123456789", ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]))


def deva_to_latin(text):
    """Devanagari in rough English letters (a consonant's own "a" is written unless a vowel sign,
    a virama or the end of the word follows)."""
    import unicodedata
    text = unicodedata.normalize("NFC", text)
    out, i = [], 0
    while i < len(text):
        c = text[i]
        if i + 1 < len(text) and text[i + 1] == "\u093c" and c + "\u093c" in DEVA_CONS:
            c, i = c + "\u093c", i + 1
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if c in DEVA_CONS:
            out.append(DEVA_CONS[c])
            if nxt and nxt not in DEVA_SIGNS and nxt != "\u094d" and unicodedata.category(nxt)[0] == "L":
                out.append("a")
        elif c != "\u094d":
            out.append(DEVA_VOWELS.get(c) or DEVA_SIGNS.get(c) or c)
        i += 1
    return "".join(out)


def sound_key(text):
    """Roman Urdu or Devanagari as a loose sound key: letters only; long and short vowels, e/i and
    o/u alike; h after a consonant, a final nasal n or h, and doubled letters dropped."""
    import re
    text = deva_to_latin(text).lower()
    text = re.sub(r"\d", lambda m: f" {DIGIT_WORDS[m.group()]} ", text)
    text = re.sub(r"[^a-z ]", " ", text)
    for a, b in SOUND_SAME:
        text = text.replace(a, b)
    text = re.sub(r"(?<=[bcdgjklmnprstv])h", "", text).replace("e", "i").replace("o", "u")
    text = re.sub(r"[aiu]+", lambda m: m.group()[0], text)
    text = "".join(re.sub(r"(?<=[aiu])[nh]$", "", w) for w in text.split())
    return re.sub(r"(.)\1+", r"\1", text)


def sound_score(heard, roman):
    """How alike a line sounds (heard in Devanagari) and its Roman Urdu, 0-1."""
    import difflib
    a, b = sound_key(heard), sound_key(roman)
    if not a or not b:
        return 0.0
    m = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return min(m.ratio(), sum(x.size for x in m.get_matching_blocks()) / len(b))


def check_sounds(d, rows, report):
    """Urdu lines: hear each checked line in Hindi script, keep it in Roman Urdu as "heard", and
    flag ("sound_off") a line that sounds clearly unlike its Roman Urdu. Only a flag: the take
    is kept either way."""
    import gc
    todo = [r for r in rows if r["id"] in report and not report[r["id"]].get("short")
            and (d / "lines" / f"line_{r['id']}.wav").exists()]
    if not todo:
        return
    texts = [plain(r["subtitle"]) for r in todo]
    romans = roman_texts(texts, d / ROMAN_SUBS, english_hints(todo))
    log.info("Listening for the vowels (faster-whisper %s, Hindi script)...", WHISPER_MODEL)
    model = whisper_model(WHISPER_MODEL, WHISPER_LISTEN_DEVICE)
    heard = {}
    for r, roman in zip(todo, romans):
        if needs_roman(roman):
            continue                                   # no Roman Urdu to compare with
        segments, _ = model.transcribe(load_mono(d / "lines" / f"line_{r['id']}.wav", 16000), language="hi",
                                       beam_size=5)
        heard[r["id"]] = "".join(s.text for s in segments).strip()
        score = sound_score(heard[r["id"]], roman)
        report[r["id"]]["sound"] = round(score, 2)
        if score < SOUND_FLAG:
            report[r["id"]]["sound_off"] = True
            log.info("line %s: sounds unlike its text (%.0f%%): listen", r["id"], score * 100)
    del model
    gc.collect()
    for k, text in heard.items():
        # Letter by letter, not with Gemini: Gemini would quietly fix what was misheard.
        report[k]["heard"] = heard_roman(text)


def heard_roman(text):
    """Devanagari Whisper heard, in plain Roman letters ("koee chakar naheen" -> "koi chakar nahin")."""
    import re
    text = deva_to_latin(text).replace("ph", "f")
    text = re.sub(r"ee(?=n?\b)", "i", text)
    return re.sub(r"aa\b", "a", text)


def cmd_check(args):
    """Transcribe every generated line back with Whisper. Lines that came out garbled
    (little overlap with their text) move to rejected/, so mix keeps the original
    voice there instead of playing noise. Scores go to check.json."""
    import gc
    import json

    d = work_dir(args.name)
    rows = read_lines(d)
    # Urdu lines are checked with the Urdu-trained Whisper (turbo is weak on Urdu).
    model_name = WHISPER_MODELS.get(args.language, WHISPER_MODEL)
    log.info("Checking with faster-whisper %s", model_name)
    model = whisper_model(model_name)
    rejected = d / "rejected"
    rejected.mkdir(exist_ok=True)
    only = {s.strip() for s in args.only.split(",")} if args.only else None
    # With --only, the other lines keep their earlier scores.
    report = read_json(d / "check.json", {}) if only else {}
    for r in rows:
        if only is not None and r["id"] not in only:
            continue
        report.pop(r["id"], None)
        line = d / "lines" / f"line_{r['id']}.wav"
        if not line.exists():
            continue
        expected = plain(r["target_text"] if args.language == "hi" else r["subtitle"])
        if syllables(expected) <= SHORT_CHECK_SYLLABLES:
            # Whisper cannot judge a word or two (it hears "Him?" as "Thank you."):
            # the take is kept, and you listen to it yourself.
            report[r["id"]] = {"score": None, "ok": True, "short": True}
            log.info("line %s: too short to check, kept: listen to it", r["id"])
            continue
        # Forcing Hindi makes Whisper write Devanagari, comparable with target_text.
        segments, _ = model.transcribe(load_mono(line, 16000), language=args.language, beam_size=5)
        heard = "".join(s.text for s in segments)
        score = check_score(heard, expected)
        ok = score >= args.threshold
        # A garbled take falls back to the original voice only if the actor spoke English;
        # an Urdu original never stays in the dub, so the take is kept and flagged.
        fallback = not ok and original_is_english(r, args.source_language)
        report[r["id"]] = {"score": round(score, 2), "ok": ok, **({} if ok else {"kept_dub": not fallback})}
        if fallback:
            os.replace(line, rejected / line.name)
        log.info("line %s: %.0f%% match%s", r["id"], score * 100,
                 "" if ok else "  -> rejected, original voice kept" if fallback
                 else "  -> low match, dub kept (the original is not English): check it")
    if args.language == "ur":
        del model
        gc.collect()                                   # one Whisper at a time on a small GPU
        try:
            check_sounds(d, [r for r in rows if only is None or r["id"] in only], report)
        except Exception as e:  # noqa: BLE001  (a hint only: never fails the dub)
            log.warning("Could not listen for the vowels: %s", str(e)[:200])
    (d / "check.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------- mix

def rms(a):
    return float(np.sqrt(np.mean(a ** 2))) if len(a) else 0.0


def speech_rms(a, frame=1024):
    """RMS of the louder frames only (within 30 dB of the loudest), i.e. of the speech
    without the pauses around and inside it."""
    n = len(a) // frame
    if n < 2:
        return rms(a)
    levels = np.sqrt(np.mean(a[: n * frame].reshape(n, frame) ** 2, axis=1))
    loud = levels[levels > levels.max() * 10 ** (-30 / 20)]
    return float(np.sqrt(np.mean(loud ** 2))) if len(loud) else rms(a)


MIX_FADE = 0.04   # seconds of fade where the original voice track gives way to a dubbed line
# Whisper's times are tight: a line often ends before the actor's last vowel has died away,
# or starts after the first sound. Those 0.1-0.5 s of the actor's voice played as stray "aa"
# and "oh" next to the dub. The original voice stays muted past a dubbed line's edges for as
# long as it still sounds (within MIX_EDGE_DB of the line's speech level), up to these limits,
# never into another line.
MIX_EDGE_BEFORE = 0.6
MIX_EDGE_AFTER = 0.5
MIX_EDGE_DB = 30


def voice_edges(vocals, a, b, sr, lo, hi):
    """Where the actor's voice of the line at samples a..b really starts and ends: a and b
    moved out over the sound that still goes on there, within lo..hi."""
    hop = max(1, int(0.02 * sr))
    level = speech_rms(vocals[a:b])
    if level <= 0:
        return a, b
    floor = level * 10 ** (-MIX_EDGE_DB / 20)
    loud = lambda x: rms(vocals[x:x + hop]) > floor
    start = a
    while start - hop >= max(lo, a - int(MIX_EDGE_BEFORE * sr)) and loud(start - hop):
        start -= hop
    end = b
    while end + hop <= min(hi, b + int(MIX_EDGE_AFTER * sr)) and loud(end):
        end += hop
    return start, end


def cmd_mix(args):
    import librosa

    d = work_dir(args.name)
    rows = read_lines(d)
    background, _ = librosa.load(str(d / "background.wav"), sr=MIX_SR, mono=False)
    background = np.atleast_2d(background)
    vocals = load_mono(d / "vocals.wav", MIX_SR)
    n = background.shape[1]
    # The separated voice track also holds singing, laughs and crowd voices: it stays
    # everywhere except where a dubbed line plays (a song in a reel is kept).
    voice = np.zeros(n, dtype=np.float32)
    voice[:min(n, len(vocals))] = vocals[:n]
    keep = np.ones(n, dtype=np.float32)
    dubs = []

    spans = sorted((int(r["start"] * MIX_SR), int(r["end"] * MIX_SR)) for r in rows)
    for row in rows:
        a, b = int(row["start"] * MIX_SR), int(row["end"] * MIX_SR)
        original = vocals[a:b]
        line = d / "lines" / f"line_{row['id']}.wav"
        if not line.exists():
            continue                                    # untranslated lines keep the original voice
        dub_audio, dub_sr = sf.read(line)
        if dub_audio.ndim > 1:
            dub_audio = dub_audio.mean(axis=1)
        # Takes made before trim_edges may still end in a soft held "aaa": cut it here too
        # (the end only: a line's start is where it is placed).
        dub_audio = trim_edges(dub_audio, dub_sr, head=False)
        dub = librosa.resample(dub_audio.astype(np.float32), orig_sr=dub_sr, target_sr=MIX_SR)
        if rms(dub) > 0 and rms(original) > 0:
            # Match the loudness of the original line, measured on speech only: pauses
            # (in the original or between the parts of the dub) would skew the average.
            dub *= speech_rms(original) / speech_rms(dub)
        end = min(a + len(dub), n)
        lo = max([e for s0, e in spans if s0 < a] + [0])        # never into the lines around it
        hi = min([s0 for s0, _ in spans if s0 > a] + [n])
        mute_a, mute_b = voice_edges(vocals, a, min(b, n), MIX_SR, lo, hi)
        keep[mute_a:max(mute_b, end)] = 0               # the original line goes, also under a longer dub
        dubs.append((a, dub[:end - a]))

    # Soft edges (MIX_FADE seconds) where the original voice gives way to a dubbed line.
    fade = max(1, int(MIX_FADE * MIX_SR))
    c = np.concatenate([[0.0], np.cumsum(np.concatenate([np.ones(fade // 2), keep, np.ones(fade - fade // 2)]))])
    keep = ((c[fade:] - c[:-fade]) / fade)[:n].astype(np.float32)
    voice *= keep
    for a, dub in dubs:
        voice[a:a + len(dub)] += dub

    mix = background + voice[None, :]
    peak = np.max(np.abs(mix))
    if peak > 0.98:
        mix *= 0.98 / peak
    sf.write(d / "dubbed_audio.wav", mix.T, MIX_SR)
    mp3 = d / f"{args.name}_{args.language}.mp3"
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", d / "dubbed_audio.wav", "-b:a", "192k", mp3])

    tag = LANG_TAGS.get(args.language, args.language)
    srt = write_srt(d, rows, f"{args.name}_{args.language}.srt")
    subs_in = ["-i", srt] if srt else []
    subs_map = ["-map", "2:s", "-c:s", "mov_text", "-metadata:s:s:0", f"language={tag}",
                "-disposition:s:0", "default"] if srt else []

    out = d / f"{args.name}_{args.language}.mp4"
    if not (d / "clip.mp4").exists():
        # Audio-only upload: also an Ogg Opus file, the format of WhatsApp voice notes.
        ogg = d / f"{args.name}_{args.language}.ogg"
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", d / "dubbed_audio.wav", "-ac", "1", "-ar", "48000",
             "-c:a", "libopus", "-b:a", "48k", "-application", "voip", ogg])
        log.info("Done: %s and %s%s (audio only, no video)", mp3, ogg, f", with {srt}" if srt else "")
        return
    # Only the dubbed voice: with the original as a second track, players that pick the track
    # in the system's language (Windows, phones, VLC) played the original instead of the dub.
    # +faststart puts the index first, so the video starts playing at once over a slow link.
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", d / "clip.mp4", "-i", d / "dubbed_audio.wav", *subs_in,
         "-map", "0:v", "-map", "1:a", *subs_map,
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-metadata:s:a:0", f"language={tag}",
         # Full length of the video. Not -shortest: the subtitle track ends with the last
         # line, and the video was cut there (losing the ending, music and all).
         "-disposition:a:0", "default", "-movflags", "+faststart", "-t", f"{mix.shape[1] / MIX_SR:.3f}", out])
    log.info("Done: %s (dubbed voice only%s)", out, ", with subtitles" if srt else "")
    log.info("Also wrote %s%s", mp3, f" and {srt}" if srt else "")


def shows_removed_subs(d):
    """The job's "Subtitles for removed lines too" option (off: lines removed from the dub,
    where the original voice plays, get no subtitle)."""
    return bool(read_json(Path(d) / "status.json", {}).get("subs_removed"))


def english_hints(rows):
    """{Urdu line: the English it was translated from} for lines with an English original (keys
    both as written and plain()), so Roman Urdu spells names and brands as in English."""
    out = {}
    for r in rows:
        src = (r.get("source_text") or "").strip()
        if src and not needs_roman(src) and needs_roman(r.get("subtitle") or ""):
            out[r["subtitle"]] = out[plain(r["subtitle"])] = src
    return out


def write_srt(d, rows, filename):
    """Subtitles from the `subtitle` column, timed to when the dubbed line plays. Urdu lines
    are written in Roman Urdu (see ROMAN_SUBS). Lines removed from the dub are left out unless
    the job's "subs_removed" option is on."""
    def ts(t):
        ms = int(round(t * 1000))
        return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"

    starts = sorted(r["start"] for r in rows)          # all lines: a cue still ends where a removed one starts
    if not shows_removed_subs(d):
        rows = [r for r in rows if not r.get("keep")]
    texts = [plain(r["subtitle"]) for r in rows]
    hints = english_hints(rows)
    shown = dict(zip(texts, roman_texts(texts, d / ROMAN_SUBS, hints)))
    parted = [r["subtitle"] for r in rows if "|" in r["subtitle"] and needs_roman(r["subtitle"])]
    if parted:
        roman_for_edit(parted, d / ROMAN_SUBS, hints=hints)   # the page edits Urdu lines in Roman, part by part
    cues = []
    for r in rows:
        text = shown[plain(r["subtitle"])]
        if not text:
            continue
        end = r["end"]
        line = d / "lines" / f"line_{r['id']}.wav"
        if line.exists():
            end = max(end, r["start"] + sf.info(str(line)).duration)
        later = [s for s in starts if s > r["start"] + 0.01]
        if later:
            end = min(end, later[0] - 0.05)
        cues.append(f"{len(cues) + 1}\n{ts(r['start'])} --> {ts(end)}\n{text}\n")
    if not cues:
        return None
    path = d / filename
    path.write_text("\n".join(cues), encoding="utf-8")
    return path


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)

    s = sub.add_parser("prepare")
    s.add_argument("input")
    s.add_argument("--name", required=True)
    s.add_argument("--start", help="e.g. 00:12:30")
    s.add_argument("--duration", type=float, help="seconds")
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("transcribe")
    s.add_argument("--name", required=True)
    s.add_argument("--language", default="en", help="language spoken in the clip")
    s.add_argument("--force", action="store_true")
    s.add_argument("--max-gap", type=float, default=0.7, help="split a line at pauses longer than this (s)")
    s.add_argument("--no-listen", action="store_true",
                   help="keep Whisper's Urdu as it is (no AI check of names and English words)")
    s.set_defaults(func=cmd_transcribe)

    s = sub.add_parser("songs", help="mark sung lines (speaker 'song'), for lines not checked at upload")
    s.add_argument("--name", required=True)
    s.set_defaults(func=cmd_songs)

    s = sub.add_parser("diarize", help="find lines where two people talk (needs HF_TOKEN)")
    s.add_argument("--name", required=True)
    s.add_argument("--speakers", type=int, help="number of people, if known (default: detect)")
    s.set_defaults(func=cmd_diarize)

    s = sub.add_parser("translate")
    s.add_argument("--name", required=True)
    s.add_argument("--source", default="en")
    s.add_argument("--target", help="language of target_text (default: hi for Urdu subtitles, since "
                                     "XTTS needs Devanagari; otherwise the subtitle language)")
    s.add_argument("--subtitles", help="also make subtitles in this language, e.g. ur; speech then follows them")
    s.add_argument("--engine", choices=sorted(TRANSLATORS) + ["gemini", "openai"], default="google",
                   help="google (online), local (offline NLLB) or gemini (whole script, timing-aware)")
    s.set_defaults(func=cmd_translate)

    s = sub.add_parser("import-subs", help="use your own Urdu/Hindi .srt or .vtt instead of transcribe + translate")
    s.add_argument("--name", required=True)
    s.add_argument("--file", required=True)
    s.add_argument("--source", default="en", help="language spoken in the video: en (file = Urdu to say) "
                                                  "or ur (file = transcript of the Urdu dialogue)")
    s.set_defaults(func=cmd_import_subs)

    s = sub.add_parser("synth")
    s.add_argument("--name", required=True)
    s.add_argument("--engine", choices=sorted(VOICES), default="xtts",
                   help="omnivoice speaks the subtitle directly; xtts speaks target_text (Devanagari for Urdu)")
    s.add_argument("--language", help="language to speak: ur or en (default: ur for omnivoice, hi for xtts)")
    s.add_argument("--takes", type=int, default=2, help="takes per line; the best-fitting one is kept")
    s.add_argument("--turns", action="store_true",
                   help="speak back-to-back lines of one speaker in one take (OmniVoice, not English)")
    s.add_argument("--only", help="comma-separated line ids to (re)generate")
    s.add_argument("--word-effects", action="store_true",
                   help="leave room for ~stretched~ words (run the effects stage afterwards)")
    s.add_argument("--no-lengthen", action="store_true",
                   help="never rewrite a short line longer with Gemini (slow the take down instead)")
    s.add_argument("--accent", choices=[*ACCENTS, "english"], default="actor",
                   help="clear: clear English pronunciation (each line re-voiced from its own English take; "
                        "~3x slower); british, american...: the same, with that accent; actor: cloned straight "
                        "from the actor's clip. A line's own accent (lines.csv) wins.")
    s.set_defaults(func=cmd_synth)

    s = sub.add_parser("effects", help="stretch ~words~ and stress *words* in generated lines, like the actor")
    s.add_argument("--name", required=True)
    s.add_argument("--only", help="comma-separated line ids (default: all)")
    s.set_defaults(func=cmd_effects)

    s = sub.add_parser("check")
    s.add_argument("--name", required=True)
    s.add_argument("--language", default="hi", help="language spoken by the new lines: hi (XTTS Urdu), ur or en")
    s.add_argument("--threshold", type=float, default=0.35, help="minimum text match to keep a line")
    s.add_argument("--source-language", default="en",
                   help="language of the video: a failed line keeps the original voice only if it is English")
    s.add_argument("--only", help="comma-separated line ids to check (others keep their scores)")
    s.set_defaults(func=cmd_check)

    s = sub.add_parser("mix")
    s.add_argument("--name", required=True)
    s.add_argument("--language", default="hi", help="label for the output files and dubbed track, e.g. ur")
    s.add_argument("--source-language", default="en", help="language of the original audio track")
    s.set_defaults(func=cmd_mix)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
