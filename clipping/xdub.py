"""Quick dub of one clip into any language in clipping/langs.py (Clipping's "Dub to ..." list).

Not the full dubbing pipeline (that one is Urdu <-> English, with line review): the clip's own
sentences are translated by the AI, each sized to the time the speaker took, then spoken by
OmniVoice in a voice cloned from that same sentence, over the clip's music and sounds.

Outputs, in the clip job's folder:
  xdub_N/                  the clip's separated voice and background (made once, for all languages)
  xdub_N_<lang>.mp4        the dubbed clip (one audio track)
  xdub_N_<lang>.json       its lines (start, end, text) for styled subtitles
  xdub_N_<lang>.srt        its subtitles (Urdu: in Roman Urdu)
"""
import json
import logging
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

from clipping.langs import XLANGS
from dubbing import dub

log = logging.getLogger("clipper")

MIN_REF_SECONDS = 3.0        # shorter sentences borrow the voice of the clip's longest one
GAP = 0.05                   # a line ends this long before the next one starts
MAX_SPEEDUP = 1.25           # a take still too long is sped up this much at most, then cut

TRANSLATE_PROMPT = """You translate the dialogue of a short video for dubbing into {target}.
Each line below was spoken in {source} and took "seconds" to say. Write each line in natural,
everyday spoken {target}, as a native speaker would say it, keeping its meaning, tone and emotion.
The dubbed line must be spoken in about the same time: if the line is short on time, say it
more briefly and drop minor details rather than rushing. Keep names. No explanations.{script}
Lines (JSON):
{lines}"""

SHORTER_PROMPT = """These dubbing lines in {target} take too long to say. Rewrite each one in fewer
words (natural spoken {target}, same meaning) so it can be said in "seconds".{script}
Lines (JSON):
{lines}"""

SCRIPTS = {
    "zh": " Use Simplified Chinese characters.",
    "ur": " Write Urdu in Urdu script (it is read by a voice; subtitles are made separately).",
    "hi": (" Write Hindi in Devanagari script (देवनागरी), never in Urdu (Arabic) script, even where the"
           " Hindi words are the same as the original."),
    "ja": " Use natural Japanese (kanji and kana).",
}


def wrong_script(lang, text):
    """A translation in the wrong writing system (Gemini may copy Urdu for Hindi)."""
    if lang == "hi":
        return not dub.is_devanagari(text)
    if lang in ("ar", "fa", "ur"):
        return False
    return dub.is_urdu_script(text) or dub.is_devanagari(text)


def ask_lines(provider, prompt):
    """[{id, text}] from the AI (the other one if it fails)."""
    from clipping import clipper
    gemini_schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "id": {"type": "INTEGER"}, "text": {"type": "STRING"}}, "required": ["id", "text"]}}
    openai_schema = {"type": "object", "additionalProperties": False, "required": ["lines"], "properties": {
        "lines": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                             "required": ["id", "text"],
                                             "properties": {"id": {"type": "integer"}, "text": {"type": "string"}}}}}}
    order = [provider] + [p for p in ("gemini", "openai") if p != provider]
    errors = []
    for p in order:
        key = "GEMINI_API_KEY" if p == "gemini" else "OPENAI_API_KEY"
        if not os.environ.get(key):
            continue
        try:
            if p == "gemini":
                return dub.gemini_json(prompt, gemini_schema, temperature=0.4, timeout=180)
            return clipper.openai_json(prompt + "\nAnswer as {\"lines\": [...]}.", openai_schema, "lines")["lines"]
        except Exception as e:                       # noqa: BLE001  (try the other AI)
            log.warning("%s failed: %s", p, e)
            errors.append(f"{p}: {e}")
    raise RuntimeError("Could not translate the clip: " + (" | ".join(errors) or "no AI key in .env"))


def separate(d, n, clip):
    """The clip's voice and background, made once per clip (Demucs, GPU when there is one)."""
    work = d / f"xdub_{n}"
    work.mkdir(exist_ok=True)
    vocals, background = work / "vocals.wav", work / "background.wav"
    if vocals.exists() and background.exists():
        return vocals, background
    audio = work / "audio.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(clip), "-vn", "-ac", "2",
                    "-ar", str(dub.MIX_SR), str(audio)], check=True)
    try:
        import torch
        on_gpu = torch.cuda.is_available()
    except ImportError:
        on_gpu = False
    log.info("Separating the voice from the music (Demucs, %s)...", "GPU" if on_gpu else "CPU")
    cmd = [sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs", "-o", str(work / "sep"), str(audio)]
    p = subprocess.run(cmd + ["-d", "cuda" if on_gpu else "cpu"], capture_output=True, text=True)
    if p.returncode != 0 and on_gpu:
        log.warning("Demucs on the GPU failed: separating on the CPU instead")
        p = subprocess.run(cmd + ["-d", "cpu"], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("Could not separate the voice from the music: " + p.stderr.strip()[-300:])
    stems = work / "sep" / "htdemucs" / "audio"
    os.replace(stems / "vocals.wav", vocals)
    os.replace(stems / "no_vocals.wav", background)
    return vocals, background


def run(d, n, lang, provider="openai"):
    from clipping import clipper
    spec = XLANGS[lang]
    c = clipper.clip_info(d, n)
    t = clipper.read_json(d / "transcript.json")
    source = dub.LANG_NAMES.get(t["language"], t["language"])
    clip = clipper.full_clip(d, n)
    length = c["end"] - c["start"]
    game = clipper.game_units(d)            # Streamer only: game voices keep their original sound
    lines = []
    for u in t["units"][c["first"]:c["last"] + 1]:
        a, b = max(0.0, u["start"] - c["start"]), min(length, u["end"] - c["start"])
        if b - a >= 0.3 and u["text"].strip():
            lines.append({"id": len(lines), "start": round(a, 2), "end": round(b, 2), "source": u["text"].strip(),
                          "game": u["id"] in game})
    for i, ln in enumerate(lines):          # the time a line may take: until the next line starts
        ln["slot"] = round((lines[i + 1]["start"] if i + 1 < len(lines) else length) - ln["start"] - GAP, 2)
    # Game lines are dropped only now, so a streamer line still ends before the game voice after it.
    lines = [ln for ln in lines if not ln.pop("game")]
    if not lines:
        raise clipper.Fail("This clip is all game audio (Streamer only): there is no streamer speech to dub."
                           if game else "This clip has no speech to dub.")

    # 1. Translate, each line sized to its time.
    script = SCRIPTS.get(lang, "")
    log.info("Translating %d line(s) into %s...", len(lines), spec["name"])
    ask = [{"id": ln["id"], "text": ln["source"], "seconds": round(ln["end"] - ln["start"], 1)} for ln in lines]
    got = {int(x["id"]): (x.get("text") or "").strip() for x in ask_lines(
        provider, TRANSLATE_PROMPT.format(target=spec["name"], source=source, script=script,
                                          lines=json.dumps(ask, ensure_ascii=False, indent=1)))}
    for ln in lines:
        ln["text"] = got.get(ln["id"]) or ""
    wrong = [ln for ln in lines if ln["text"] and wrong_script(lang, ln["text"])]
    if wrong:
        log.info("%d line(s) came back in the wrong script: asking again", len(wrong))
        again = [{"id": ln["id"], "text": ln["source"], "seconds": round(ln["end"] - ln["start"], 1)} for ln in wrong]
        note = f" IMPORTANT: the last answer was in the wrong script.{script}"
        try:
            for x in ask_lines(provider, TRANSLATE_PROMPT.format(
                    target=spec["name"], source=source, script=note,
                    lines=json.dumps(again, ensure_ascii=False, indent=1))):
                for ln in wrong:
                    if ln["id"] == int(x["id"]) and not wrong_script(lang, (x.get("text") or "").strip()):
                        ln["text"] = x["text"].strip()
        except RuntimeError as e:
            log.warning("could not translate again: %s", e)
    if lang == "hi":
        # Hindi and Urdu are one spoken language, so the AI often hands back the Urdu script:
        # Google converts it to Devanagari (as the dubbing pipeline does for the XTTS voice).
        for ln in lines:
            if ln["text"] and wrong_script("hi", ln["text"]):
                try:
                    ln["text"] = dub.google_translate(ln["text"], "ur", "hi")
                except Exception as e:                # noqa: BLE001
                    log.warning("could not write line %d in Devanagari: %s", ln["id"], e)

    # 2. Voices: each line cloned from its own sentence (long enough), else from the longest one.
    vocals_path, background_path = separate(d, n, clip)
    vocals = dub.load_mono(vocals_path, dub.MIX_SR)
    log.info("Loading OmniVoice (%s)...", spec["name"])
    engine = dub.OmniVoiceVoice(language=spec["omni"])
    refs = d / f"xdub_{n}" / "refs"
    refs.mkdir(exist_ok=True)

    def voice_of(ln):
        a, b = int(ln["start"] * dub.MIX_SR), int(ln["end"] * dub.MIX_SR)
        path = refs / f"ref_{ln['id']}.wav"
        sf.write(path, np.concatenate([vocals[a:b], np.zeros(int(dub.REF_TAIL_SECONDS * dub.MIX_SR), np.float32)]),
                 dub.MIX_SR)
        return engine.model.create_voice_clone_prompt(ref_audio=str(path), ref_text=ln["source"])

    longest = max(lines, key=lambda ln: ln["end"] - ln["start"])
    shared = voice_of(longest)
    voices = {ln["id"]: (voice_of(ln) if ln["end"] - ln["start"] >= MIN_REF_SECONDS else shared) for ln in lines}

    # 3. Lines too long for their time (by OmniVoice's own estimate): the AI shortens them once.
    def natural(ln):
        try:
            return engine.natural_seconds(ln["text"], voices[ln["id"]])
        except Exception:                     # noqa: BLE001  (the estimate is a private helper)
            return None
    long_ones = [ln for ln in lines if ln["text"] and (natural(ln) or 0) * dub.OMNIVOICE_FASTEST > ln["slot"]]
    if long_ones:
        log.info("Shortening %d line(s) that would not fit...", len(long_ones))
        ask = [{"id": ln["id"], "text": ln["text"], "seconds": ln["slot"]} for ln in long_ones]
        try:
            for x in ask_lines(provider, SHORTER_PROMPT.format(target=spec["name"], script=script,
                                                               lines=json.dumps(ask, ensure_ascii=False, indent=1))):
                for ln in long_ones:
                    if ln["id"] == int(x["id"]) and (x.get("text") or "").strip():
                        ln["text"] = x["text"].strip()
        except RuntimeError as e:
            log.warning("could not shorten: %s", e)

    # 4. Speak each line, sized to its time.
    import librosa
    takes = []
    for ln in lines:
        if not ln["text"]:
            continue
        nat = natural(ln)
        want = min(ln["end"] - ln["start"] if nat is None else max(nat, ln["end"] - ln["start"]), ln["slot"])
        log.info("line %d (%.1f s): %s", ln["id"], want, ln["text"])
        wav = engine.speak(ln["text"], voices[ln["id"]], duration=max(0.5, want))
        wav = librosa.effects.trim(wav, top_db=40)[0]
        wav = librosa.resample(wav, orig_sr=engine.sr, target_sr=dub.MIX_SR)
        room = int(ln["slot"] * dub.MIX_SR)
        if len(wav) > room:
            rate = min(MAX_SPEEDUP, len(wav) / room)
            wav = librosa.effects.time_stretch(wav, rate=rate)
            if len(wav) > room:                        # still too long: end it with a short fade
                fade = min(len(wav), int(0.08 * dub.MIX_SR))
                wav = wav[:room]
                wav[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        ln["plays"] = round(len(wav) / dub.MIX_SR, 2)
        takes.append((ln, wav.astype(np.float32)))

    # 5. Mix: the original voice gives way where a dubbed line plays; music and sounds stay.
    background, _ = librosa.load(str(background_path), sr=dub.MIX_SR, mono=False)
    background = np.atleast_2d(background)
    total = background.shape[1]
    voice = np.zeros(total, dtype=np.float32)
    voice[:min(total, len(vocals))] = vocals[:total]
    keep = np.ones(total, dtype=np.float32)
    for ln, wav in takes:
        a = int(ln["start"] * dub.MIX_SR)
        original = vocals[a:int(ln["end"] * dub.MIX_SR)]
        if dub.rms(wav) > 0 and dub.rms(original) > 0:
            wav *= dub.speech_rms(original) / dub.speech_rms(wav)
        keep[a:min(total, max(int(ln["end"] * dub.MIX_SR), a + len(wav)))] = 0
    fade = max(1, int(dub.MIX_FADE * dub.MIX_SR))
    cs = np.concatenate([[0.0], np.cumsum(np.concatenate([np.ones(fade // 2), keep, np.ones(fade - fade // 2)]))])
    voice *= ((cs[fade:] - cs[:-fade]) / fade)[:total].astype(np.float32)
    for ln, wav in takes:
        a = int(ln["start"] * dub.MIX_SR)
        end = min(total, a + len(wav))
        voice[a:end] += wav[:end - a]
    mix = background + voice[None, :]
    peak = np.max(np.abs(mix))
    if peak > 0.98:
        mix *= 0.98 / peak
    wav_out = d / f"xdub_{n}" / f"dubbed_{lang}.wav"
    sf.write(wav_out, mix.T, dub.MIX_SR)

    # 6. Subtitles (Urdu in Roman Urdu, as everywhere) and the video, with only the dubbed voice.
    shown = [ln["text"] for ln, _ in takes]
    if lang == "ur":
        shown = dub.roman_texts(shown, d / dub.ROMAN_SUBS)
    subs = [{"start": ln["start"], "end": round(ln["start"] + ln["plays"], 2), "text": s}
            for (ln, _), s in zip(takes, shown)]
    clipper.write_json(d / f"xdub_{n}_{lang}.json", {"lang": lang, "lines": subs})

    def ts(x):
        ms = int(round(x * 1000))
        return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"
    srt = d / f"xdub_{n}_{lang}.srt"
    srt.write_text("\n".join(f"{i}\n{ts(s['start'])} --> {ts(s['end'])}\n{s['text']}\n"
                             for i, s in enumerate(subs, 1)), encoding="utf-8")
    out = d / f"xdub_{n}_{lang}.mp4"
    clipper.ffmpeg("-i", clip, "-i", wav_out, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                   "-b:a", "192k", "-movflags", "+faststart", "-t", f"{length:.3f}", out)
    log.info("Done: %s (%d line(s) in %s)", out, len(takes), spec["name"])
