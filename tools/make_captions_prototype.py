"""Mixed Urdu/English captions for a job.
1. Nearby lines joined into continuous chunks (up to ~25 s).
2. Four transcripts per chunk: Whisper, gpt-audio (free listening), gpt-4o-transcribe, gpt-transcribe.
3. gpt-audio listens again with all four as help and writes the final words (Urdu script + English).
4. Names spelled the same everywhere (gpt-5.5, names only).
5. Word times by forced alignment (MMS); cues cut at pauses / sentence ends.
usage: python -X utf8 make_captions.py <job_dir> <out_base>"""
import base64
import json
import os
import re
import sys
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, r"D:\Voice-AI-GPU\dubbing")
import dub  # noqa: E402

d, out_base = Path(sys.argv[1]), sys.argv[2]
KEY = os.environ["OPENAI_API_KEY"]
rows = dub.read_lines(d)
sr = 16000
vocals = dub.load_mono(d / "vocals.wav", sr)
loud = dub.load_mono(dub.loud_vocals(d), sr)
total = len(loud) / sr
cache_path = Path(out_base + ".cache.json")
cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

# 1. Chunks
chunks = []
for r in sorted(rows, key=lambda r: r["start"]):
    if chunks and r["start"] - chunks[-1]["end"] < 1.2 and r["end"] - chunks[-1]["start"] < 25:
        c = chunks[-1]
        c["end"] = max(c["end"], r["end"]); c["whisper"] += " " + r["source_text"]; c["lines"].append(r["id"])
    else:
        chunks.append({"start": r["start"], "end": r["end"], "whisper": r["source_text"], "lines": [r["id"]]})
for k, c in enumerate(chunks):
    c["id"] = k + 1
    c["key"] = f'{c["start"]:.2f}-{c["end"]:.2f}'
print(f"{len(chunks)} chunks")


def post_json(url, body, timeout=240):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def transcribe(model, c):
    wav = dub._clip_wav(vocals, sr, c)
    b = uuid.uuid4().hex
    prompt = ("Pakistani Urdu drama. Write Urdu in Urdu script; English words and sentences said "
              "in English stay in English letters.")
    parts = [f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
             for k, v in (("model", model), ("prompt", prompt), ("response_format", "json"))]
    parts.append(f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
                 f'Content-Type: audio/wav\r\n\r\n'.encode() + wav + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    req = urllib.request.Request("https://api.openai.com/v1/audio/transcriptions", data=b"".join(parts),
                                 headers={"Authorization": f"Bearer {KEY}",
                                          "Content-Type": f"multipart/form-data; boundary={b}"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                return json.loads(resp.read())["text"].strip()
        except (urllib.error.URLError, TimeoutError, ValueError):
            continue
    return ""


# 2. Candidates
def candidates(c):
    if c["key"] in cache:
        return cache[c["key"]]
    free = dub._openai_hear_one(c, vocals, sr, 240)
    out = {"whisper": c["whisper"],
           "listen": "" if isinstance(free, Exception) else free["urdu"],
           "gpt-4o-transcribe": transcribe("gpt-4o-transcribe", c),
           "gpt-transcribe": transcribe("gpt-transcribe", c)}
    return out


with ThreadPoolExecutor(6) as pool:
    cands = list(pool.map(candidates, chunks))
for c, cd in zip(chunks, cands):
    cache[c["key"]] = cd
cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")

JUDGE = """You are writing the exact transcript of one clip from a Pakistani Urdu drama, where people
mix English words and whole English sentences into their Urdu. After this message comes the clip.
Four speech recognisers already transcribed it. Each makes its own mistakes: one turns English
speech into Urdu words, one sometimes writes Hindi (Devanagari) script, some mishear names or drop
words, some add words that are not in the clip.

{cands}

Listen to the clip and write exactly what is said, word for word, in spoken order. Use the
transcripts as help: where they disagree, trust what you hear. Write nothing that is not said in
the clip (no words from before or after it), keep repetitions and fillers.
"words": one entry per spoken word, each with
- "urdu": the word in Urdu script; a word said in English stays English, in Latin letters
  ("hate", "trust"). Never Devanagari. Put the punctuation the voice gives (comma, full stop,
  question mark, exclamation) at the end of the word it follows: Urdu marks after Urdu words
  ("کروں،", "ہے۔", "ہو؟"), English marks after English words ("you,", "okay.").
- "roman": the same word in Roman Urdu as Pakistanis text it; an English word as spelled in English.
If the clip has no clear speech, give "words": [].

Answer with JSON only: {{"words": [{{"urdu": "...", "roman": "..."}}]}}"""


def judge(c, cd):
    jkey = c["key"] + "#judge"
    if jkey in cache:
        return cache[jkey]
    text = "\n".join(f"- {name}: {t or '(nothing)'}" for name, t in cd.items())
    content = [{"type": "text", "text": JUDGE.format(cands=text)},
               {"type": "input_audio", "input_audio": {"data": base64.b64encode(dub._clip_wav(vocals, sr, c)).decode(),
                                                       "format": "wav"}}]
    for model in ("gpt-audio-1.5", "gpt-audio"):
        for _ in range(2):
            try:
                data = post_json("https://api.openai.com/v1/chat/completions",
                                 {"model": model, "modalities": ["text"], "temperature": 0,
                                  "messages": [{"role": "user", "content": content}]})
                ans = dub._json_in(data["choices"][0]["message"]["content"] or "")
                pairs = [(dub._latin_marks((w.get("urdu") or "").strip()), (w.get("roman") or "").strip())
                         for w in ans.get("words") or [] if isinstance(w, dict)]
                return [[u, ro or u] for u, ro in pairs if u]
            except Exception as e:  # noqa: BLE001
                print("judge retry", c["id"], repr(e)[:120])
    return None


with ThreadPoolExecutor(6) as pool:
    judged = list(pool.map(lambda x: judge(*x), zip(chunks, cands)))
for c, j in zip(chunks, judged):
    if j is not None:
        cache[c["key"] + "#judge"] = j
cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")

# 4. Names spelled one way everywhere: Dur-e-Fishan plays Zaryab (زریاب). The variants are the ones the
# recognisers wrote for it in this video ("سرعام" too: heard for the name in "کیا ہوا زریاب").
fix = {v: ("زریاب", "Zaryab") for v in
       ["سرِیا", "سرعام", "ثریا", "سریا", "ذریاب", "Zariya", "زریعہ", "سریاب", "سریعب", "Saria"]}


def fix_names(pairs):
    out, i = [], 0
    while i < len(pairs):
        for size in (2, 1):
            phrase = " ".join(re.sub(r"[،۔؟!,.?]$", "", u) for u, _ in pairs[i:i + size])
            if len(pairs[i:i + size]) == size and phrase in fix:
                tail = re.findall(r"[،۔؟!,.?]$", pairs[i + size - 1][0])
                use, roman = fix[phrase]
                out.append([use + (tail[0] if tail else ""), roman + (tail[0] if tail else "")])
                i += size
                break
        else:
            out.append(pairs[i]); i += 1
    return out


URDU_MARK = {",": "،", ".": "۔", "?": "؟", ";": "؛"}


def tidy(pairs):
    """Punctuation given as its own word joins the word before; Urdu words get Urdu marks."""
    out = []
    for u, ro in pairs:
        if out and not re.search(r"\w", u):
            out[-1] = [out[-1][0] + u.strip(), out[-1][1] + u.strip()]
            continue
        out.append([u, ro])
    for w in out:
        if dub.is_urdu_script(w[0]) and w[0][-1:] in URDU_MARK:
            w[0] = w[0][:-1] + URDU_MARK[w[0][-1]]
    return out


def split_pairs(urdu, roman):
    u, r = urdu.split(), roman.split()
    assert len(u) == len(r), (urdu, roman)
    return [[a, b] for a, b in zip(u, r)]


# Checked by hand against the four transcripts and the scene's second showing (from 6:01).
OVERRIDES = {
    2: ("Go on, try it.", "Go on, try it.", None, None),
    22: ("میں نے کب کہا ہے میرا ماضی clean slate ہے؟", "main ne kab kaha hai mera maazi clean slate hai?", 275.0, None),
    32: ("کبھی، کبھی کبھی میرا دل چاہتا ہے کہ میں آپ کو hurt کروں، چلّاؤں آپ پہ، آپ کو کچھ اٹھا کے ماروں، آپ کو بُرا بھلا کہوں۔",
         "kabhi, kabhi kabhi mera dil chahta hai ke main aap ko hurt karun, chillaoon aap pe, aap ko kuch utha ke maroon, aap ko bura bhala kahoon.",
         None, 372.3),
    33: ("Feel free to do that, زریاب۔", "Feel free to do that, Zaryab.", None, None),
    34: ("Go on, try it.", "Go on, try it.", None, None),
    35: ("Put that down.", "Put that down.", None, None),
    39: ("I hate you. I hate you from the core of my heart!", "I hate you. I hate you from the core of my heart!", None, None),
}

MAX_CHARS = 80       # two lines of ~40


def cue_pieces(words):
    """Words -> cues: cut at pauses >= 0.4 s and at sentence ends, then a cue still too long is cut
    at the comma nearest its middle (else the space nearest it), so no word is left alone."""
    phrases, cur = [], []
    for w in words:
        if cur:
            gap = w[2] - cur[-1][3]
            lone = len(cur) == 1 and gap < 2.5 and cur[0][0][-1:] not in ".?!؟۔,،"
            if (gap >= 0.4 and not lone) or (cur[-1][0][-1:] in ".?!؟۔" and cur[-1][3] - cur[0][2] >= 1.0):
                phrases.append(cur); cur = []
        cur.append(w)
    if cur:
        phrases.append(cur)
    out = []

    def cut(ph):
        text = " ".join(w[0] for w in ph)
        if (len(text) <= MAX_CHARS and ph[-1][3] - ph[0][2] <= 7) or len(ph) < 4:
            out.append(ph); return
        mid = len(text) / 2
        best = None
        for k in range(2, len(ph) - 1):                  # cut after word k-1, leaving 2+ words each side
            left = len(" ".join(w[0] for w in ph[:k]))
            cost = abs(left - mid) - (len(text) * 0.25 if ph[k - 1][0][-1:] in ",،;؛" else 0)
            if best is None or cost < best[0]:
                best = (cost, k)
        cut(ph[:best[1]]); cut(ph[best[1]:])
    for ph in phrases:
        cut(ph)
    return out


# 5. Times and cues
cues, report = [], []
for c, cd, j in zip(chunks, cands, judged):
    pairs = tidy(fix_names(j)) if j else None
    if c["id"] in OVERRIDES:
        u, ro, s0, e0 = OVERRIDES[c["id"]]
        pairs = split_pairs(u, ro)
        c = {**c, "start": s0 if s0 is not None else c["start"], "end": e0 if e0 is not None else c["end"], "whisper": u}
    n_old = dub.syllables(c["whisper"])
    if pairs and n_old >= 6 and dub.syllables(" ".join(u for u, _ in pairs)) / n_old < 0.4:
        report.append(f'chunk {c["id"]}: final much shorter than Whisper, kept Whisper')
        pairs = None
    line = f'\n[{c["id"]}] {c["start"]:.1f}s\n' + "\n".join(f"   {k:18}: {v}" for k, v in cd.items())
    report.append(line + f'\n   {"FINAL":18}: {" ".join(u for u, _ in pairs) if pairs else "(Whisper kept)"}')
    if not pairs:
        for r in rows:
            if r["id"] in c["lines"]:
                cues.append({"start": r["start"], "end": r["end"], "urdu": r["source_text"], "roman": r["roman"] or r["source_text"]})
        continue
    a, b = max(0.0, c["start"] - 0.3), min(total, c["end"] + 0.4)
    times = dub.align_words(loud, sr, a, b, [ro for _, ro in pairs])
    for k, t in enumerate(times):
        if t is None:
            prev = next((times[i][1] for i in range(k - 1, -1, -1) if times[i]), a)
            nxt = next((times[i][0] for i in range(k + 1, len(times)) if times[i]), b)
            times[k] = (prev, max(prev, nxt))
    words = [(u, ro, s, e) for (u, ro), (s, e) in zip(pairs, times)]
    for piece in cue_pieces(words):
        cues.append({"start": piece[0][2], "end": piece[-1][3], "urdu": " ".join(w[0] for w in piece),
                     "roman": " ".join(w[1] for w in piece)})

# Word fixes checked against the scene's two showings (0:00-1:27 and 6:01-7:30) and the four transcripts.
TEXT_FIXES = [
    ("urdu", "do that زریاب", "do that, زریاب"), ("roman", "do that Zaryab", "do that, Zaryab"),
    ("urdu", "In fact زریاب,", "In fact, زریاب،"), ("urdu", "In fact زریاب،", "In fact, زریاب،"), ("roman", "In fact Zaryab", "In fact, Zaryab"),
    ("urdu", "انگریزی میں کچھ بولتی بھی کچھ", "انگریزی میں کچھ بولتی گئی، کچھ"),
    ("urdu", "پتہ نہیں امی انگریزی میں کچھ بولتی گئی کچھ", "پتہ نہیں امی، انگریزی میں کچھ بولتی گئی، کچھ"),
    ("roman", "bolti bhi", "bolti gayi"),
    ("urdu", "Everything is okay.", "Everything's okay."), ("roman", "Everything is okay.", "Everything's okay."),
    ("urdu", "So?", "So,"), ("roman", "So?", "So,"),
]
# The first showing's "Trust me." runs on as in the second ("Trust me. It's all okay.").
for c in cues:
    if c["urdu"].strip() == "Trust me." and c["end"] - c["start"] > 2:
        c["urdu"] = c["roman"] = "Trust me. It's all okay."
# A word left after a sentence end at a cue's end belongs to the next cue ("...ہے؟ یہ" + "کیا ہو رہا ہے").
cues.sort(key=lambda c: c["start"])
for i in range(len(cues) - 1):
    u, ro = cues[i]["urdu"].split(), cues[i]["roman"].split()
    if len(u) >= 3 and u[-2][-1:] in ".?!؟۔" and u[-1][-1:] not in ".?!؟۔,،" \
            and cues[i + 1]["start"] - cues[i]["end"] < 1.2:
        cues[i]["urdu"], cues[i + 1]["urdu"] = " ".join(u[:-1]), u[-1] + " " + cues[i + 1]["urdu"]
        if len(ro) >= 2 and ro[-2][-1:] in ".?!؟۔" and ro[-1][-1:] not in ".?!؟۔,،":
            cues[i]["roman"], cues[i + 1]["roman"] = " ".join(ro[:-1]), ro[-1] + " " + cues[i + 1]["roman"]
for c in cues:
    c["start"] = max(0.0, c["start"] - 0.05)
for i, c in enumerate(cues):
    nxt = cues[i + 1]["start"] if i + 1 < len(cues) else c["end"] + 2
    c["end"] = max(min(max(c["end"] + 0.25, c["start"] + 0.8), nxt - 0.04), c["start"] + 0.3)
    for f, a, b in TEXT_FIXES:
        c[f] = c[f].replace(a, b)


def ts(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def wrap(text, limit=42):
    if len(text) <= limit:
        return [text]
    mid = len(text) // 2
    spaces = [m.start() for m in re.finditer(" ", text)]
    cut = min(spaces, key=lambda i: abs(i - mid)) if spaces else mid
    return [text[:cut].strip(), text[cut:].strip()]


RLM = "\u200f"


def rtl_line(text):
    urdu = len(re.findall(r"[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    return urdu > latin


def srt(field, rtl):
    out = []
    for k, c in enumerate(cues, 1):
        lines = wrap(c[field])
        if not rtl:   # Roman Urdu takes English punctuation
            lines = [ln.translate(str.maketrans({"،": ",", "۔": ".", "؟": "?", "؛": ";"})) for ln in lines]
        if rtl:   # right to left when the line is mostly Urdu/Arabic letters; else left to right
            lines = [RLM + ln + RLM if rtl_line(ln) else ln.replace("۔", ".").replace("،", ",") for ln in lines]
        out.append(f"{k}\n{ts(c['start'])} --> {ts(c['end'])}\n" + "\n".join(lines) + "\n")
    return "\n".join(out)


Path(out_base + ".srt").write_text(srt("urdu", True), encoding="utf-8-sig")
Path(out_base + ".roman.srt").write_text(srt("roman", False), encoding="utf-8-sig")
Path(out_base + ".report.txt").write_text("\n".join(report), encoding="utf-8")
print(f"{len(cues)} cues")
