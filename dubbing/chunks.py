"""Long videos in parts: the studio takes up to 5 minutes per upload.

  split  VIDEO        -> "<name> parts" folder next to the video, with Part 01.mp4, Part 02.mp4 ...
                         each under 5 minutes, cut where nobody is speaking (never mid-sentence)
  join   PARTS_FOLDER -> finds the dubbed job of each part (by its file name), and joins them
                         into one video: "<name>_en.mp4" (+ .srt, .mp3) in that folder

Dub each part in the studio in between (upload "Part 01 - ....mp4", Generate, check, ...).
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

PART_MAX = 295.0          # seconds; the studio's limit is 300
PART_MIN = 200.0          # look for a quiet moment between PART_MIN and PART_MAX into each part
SR = 16000
HERE = Path(__file__).resolve().parent
WORK_DIRS = [Path(os.environ.get("DUB_WORK_DIR", HERE / "work")), HERE / "work",   # DUB_WORK_DIR: Colab (Drive)
             Path(r"D:\Voice-AI-GPU\dubbing\work"), Path(r"D:\Voice-AI\dubbing\work")]


def run(cmd):
    subprocess.run([str(c) for c in cmd], check=True)


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def load_audio(path):
    """The whole soundtrack, mono 16 kHz."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def cut_points(audio, total):
    """Where to cut: in each part's last stretch (PART_MIN..PART_MAX s), the middle of the
    longest pause in speech; if there is none, the quietest moment."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    speech = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=250, speech_pad_ms=60))
    pauses, prev = [], 0.0
    for s in speech:
        a, b = s["start"] / SR, s["end"] / SR
        if a > prev:
            pauses.append((prev, a))
        prev = b
    pauses.append((prev, total))

    cuts, start = [], 0.0
    while total - start > PART_MAX:
        lo, hi = start + PART_MIN, start + PART_MAX
        inside = [(max(a, lo), min(b, hi)) for a, b in pauses if b > lo and a < hi]
        inside = [(a, b) for a, b in inside if b - a > 0.1]
        if inside:
            a, b = max(inside, key=lambda p: (p[1] - p[0], p[0]))   # longest pause (later wins a tie)
            cut = (a + b) / 2
            how = f"pause of {b - a:.1f}s"
        else:                                                      # nonstop talk: the quietest 0.2 s
            win = int(0.2 * SR)
            seg = audio[int(lo * SR):int(hi * SR)]
            n = len(seg) // win
            energy = (seg[:n * win].reshape(n, win) ** 2).mean(axis=1)
            cut = lo + (int(energy.argmin()) + 0.5) * 0.2
            how = "no pause found: quietest moment"
        cuts.append((round(cut, 2), how))
        start = cut
    return cuts


def cmd_split(args):
    video = Path(args.video).resolve()
    total = duration(video)
    name = re.sub(r"[^\w\- ]+", " ", video.stem).strip() or "video"
    out = video.parent / f"{name} parts"
    out.mkdir(exist_ok=True)
    print(f"{video.name}: {total / 60:.1f} min. Finding quiet moments to cut at...", flush=True)
    cuts = cut_points(load_audio(video), total)
    bounds = [0.0] + [c for c, _ in cuts] + [total]
    parts = []
    for k in range(len(bounds) - 1):
        a, b = bounds[k], bounds[k + 1]
        file = out / f"Part {k + 1:02d} - {name}.mp4"
        why = f" (cut at {cuts[k][1]})" if k < len(cuts) else ""
        print(f"  Part {k + 1:02d}: {a / 60:5.2f} - {b / 60:5.2f} min ({b - a:.0f} s){why}", flush=True)
        # Re-encoded so each cut lands exactly on its time (a copy would cut at keyframes).
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{a:.3f}", "-i", video, "-t", f"{b - a:.3f}",
             "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-c:a", "aac", "-b:a", "192k", file])
        parts.append({"file": file.name, "start": a, "end": b})
    (out / "parts.json").write_text(json.dumps({"video": str(video), "name": name, "parts": parts}, indent=1),
                                    encoding="utf-8")
    print(f"\n{len(parts)} parts in: {out}\nDub them in the studio one by one, then run join on this folder.")


def find_job(part_file):
    """The newest finished studio job made from this part file."""
    best = None
    for work in dict.fromkeys(WORK_DIRS):
        if not work.exists():
            continue
        for status in work.glob("job_*/status.json"):
            try:
                st = json.loads(status.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if st.get("filename") != part_file:
                continue
            d = status.parent
            videos = sorted(d.glob(f"{d.name}_*.mp4"), key=lambda p: p.stat().st_mtime)
            if not videos:
                continue
            t = videos[-1].stat().st_mtime
            if best is None or t > best[0]:
                best = (t, d, videos[-1])
    return best


def srt_time(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def parse_srt(text):
    """[(start, end, text)] from an .srt file."""
    cues = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "").strip()):
        lines = block.split("\n")
        for i, line in enumerate(lines):
            m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", line)
            if m:
                g = [int(x) for x in m.groups()]
                cues.append((g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000,
                             g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000, "\n".join(lines[i + 1:]).strip()))
                break
    return cues


def cmd_join(args):
    folder = Path(args.folder).resolve()
    info = json.loads((folder / "parts.json").read_text(encoding="utf-8"))
    found, missing = [], []
    for p in info["parts"]:
        job = find_job(p["file"])
        (found if job else missing).append((p, job))
    for p, job in found:
        print(f"  {p['file']}: {job[1].name} ({job[2].name})")
    if missing:
        print("\nNot dubbed yet (no finished job for these files):")
        for p, _ in missing:
            print(f"  {p['file']}")
        if not args.partial:
            sys.exit("\nDub them first, or run join with --partial to join only the dubbed parts.")
    if not found:
        sys.exit("Nothing to join yet.")

    name, lang = info["name"], found[0][1][2].stem.rsplit("_", 1)[-1]   # job_xxx_en.mp4 -> en
    out = folder / f"{name}_{lang}.mp4"
    listing = folder / "_join_list.txt"
    listing.write_text("".join(f"file '{job[2].as_posix()}'\n" for _, job in found), encoding="utf-8")
    # Video and the dubbed voice (the first audio track; older parts also had the original as
    # a second one) are copied as they are, so the parts join without re-encoding.
    joined = folder / "_joined.mp4"
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", listing,
         "-map", "0:v", "-map", "0:a:0", "-c", "copy", joined])

    # One subtitle file, each part's cues shifted by the length of the parts before it.
    cues, offset = [], 0.0
    for _, job in found:
        srt = job[1] / f"{job[1].name}_{lang}.srt"
        if srt.exists():
            cues += [(a + offset, b + offset, t) for a, b, t in parse_srt(srt.read_text(encoding="utf-8"))]
        offset += duration(job[2])
    srt_out = folder / f"{name}_{lang}.srt"
    srt_out.write_text("".join(f"{k}\n{srt_time(a)} --> {srt_time(b)}\n{t}\n\n" for k, (a, b, t) in enumerate(cues, 1)),
                       encoding="utf-8")
    run(["ffmpeg", "-y", "-v", "error", "-i", joined, "-i", srt_out, "-map", "0", "-map", "1:s", "-c", "copy",
         "-c:s", "mov_text", "-metadata:s:s:0", f"language={'eng' if lang == 'en' else lang}",
         "-disposition:a:0", "default", "-disposition:s:0", "default", "-movflags", "+faststart", out])
    run(["ffmpeg", "-y", "-v", "error", "-i", out, "-map", "0:a:0", "-b:a", "192k", folder / f"{name}_{lang}.mp3"])
    joined.unlink(missing_ok=True)
    listing.unlink(missing_ok=True)
    print(f"\nJoined {len(found)} part(s) ({duration(out) / 60:.1f} min): {out}")
    print(f"Also: {srt_out.name} and {name}_{lang}.mp3")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    s = sub.add_parser("split", help="cut a long video into parts under 5 minutes")
    s.add_argument("video")
    s.set_defaults(func=cmd_split)
    s = sub.add_parser("join", help="join the dubbed parts into one video")
    s.add_argument("folder", help="the '<name> parts' folder made by split")
    s.add_argument("--partial", action="store_true", help="join the parts dubbed so far, skipping the rest")
    s.set_defaults(func=cmd_join)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
