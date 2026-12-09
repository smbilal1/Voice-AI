"""Face-tracked 9:16 crop for Clipping's "Vertical, follow face" shape.

The clip is sampled a few times a second, faces are found with OpenCV's YuNet detector
(clipping/models/face_detection_yunet_2023mar.onnx, MIT licence, from github.com/opencv/opencv_zoo),
and a 9:16 window follows the main face like a calm camera operator: it holds still while the
face stays near the middle, glides when the face moves away, and jumps at a cut to a new shot.

The result is an ffmpeg `sendcmd` file that moves the crop window over time (crop_filter()).
Without OpenCV or the model, or with no faces found, the crop stays in the middle.
"""
import json
import logging
import subprocess
from pathlib import Path

import numpy as np

log = logging.getLogger("clipper")

MODEL = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"
SAMPLE_FPS = 6           # faces are looked for this often (per second of video)
DETECT_WIDTH = 640       # frames are scaled to this width for detection
MIN_SCORE = 0.6          # YuNet confidence below this is not a face
CUT_DIFF = 28.0          # mean grey-level change between samples that counts as a new shot
DEAD_ZONE = 0.12         # the window holds still while the face is within this share of its width
FOLLOW = 0.35            # how much of the remaining distance the window moves per sample
CMD_FPS = 15             # crop positions written per second (straight lines between them)
VERSION = 1              # bump when the tracking changes, so cached tracks are made again


def video_info(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height:format=duration", "-of", "json", str(path)],
                       capture_output=True, text=True, check=True)
    data = json.loads(p.stdout)
    s = data["streams"][0]
    return int(s["width"]), int(s["height"]), float(data["format"]["duration"])


def frames(path, width, height, fps):
    """Small BGR frames of the video, `fps` per second, as numpy arrays."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-an", "-vf", f"fps={fps},scale={width}:{height}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    size = width * height * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as p:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(height, width, 3)


def detect(path, width, height):
    """Per sample: (faces [(cx, cy, w, h, score)] as shares of the frame, grey thumbnail)."""
    import cv2

    dw = DETECT_WIDTH if width > DETECT_WIDTH else width - width % 2
    dh = round(dw * height / width / 2) * 2
    detector = cv2.FaceDetectorYN.create(str(MODEL), "", (dw, dh), MIN_SCORE, 0.3, 50)
    out = []
    for frame in frames(path, dw, dh, SAMPLE_FPS):
        _, found = detector.detect(frame)
        faces = []
        for f in found if found is not None else []:
            x, y, w, h, score = float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[-1])
            faces.append(((x + w / 2) / dw, (y + h / 2) / dh, w / dw, h / dh, score))
        thumb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
        out.append((faces, thumb.astype(np.float32)))
    return out


def shots(samples):
    """Sample index where each shot starts (a cut: the picture changes at once)."""
    starts = [0]
    for i in range(1, len(samples)):
        if float(np.mean(np.abs(samples[i][1] - samples[i - 1][1]))) > CUT_DIFF:
            starts.append(i)
    return starts


def main_face(faces, previous):
    """The face to follow: the biggest, but the one already followed while it is about as big."""
    if not faces:
        return None
    biggest = max(faces, key=lambda f: f[2] * f[3])
    if previous is not None:
        near = min(faces, key=lambda f: abs(f[0] - previous))
        if near[2] * near[3] >= 0.6 * biggest[2] * biggest[3] and abs(near[0] - previous) < 0.15:
            return near
    return biggest


def track(samples, window):
    """Centre of the crop window (share of the frame width) per sample. `window`: its width as
    a share of the frame width."""
    n = len(samples)
    centre = [0.5] * n
    starts = shots(samples) + [n]
    last_shot_centre = 0.5
    for a, b in zip(starts, starts[1:]):
        target, previous = [], None
        for i in range(a, b):
            f = main_face(samples[i][0], previous)
            previous = f[0] if f else previous
            target.append(f[0] if f else None)
        known = [t for t in target if t is not None]
        if not known:                                   # no face in this shot: stay where we were
            centre[a:b] = [last_shot_centre] * (b - a)
            continue
        # Fill samples without a face from the nearest one with a face, then drop single-sample jumps.
        filled, last = [], None
        for t in target:
            last = t if t is not None else last
            filled.append(last)
        first = next(t for t in target if t is not None)
        filled = [first if t is None else t for t in filled]
        steady = [float(np.median(filled[max(0, i - 2):i + 3])) for i in range(len(filled))]
        # The camera: starts on the face, holds inside the dead zone, then glides towards it.
        cam = steady[0]
        path = []
        for t in steady:
            gap = t - cam
            if abs(gap) > DEAD_ZONE * window:
                cam += FOLLOW * (gap - np.sign(gap) * DEAD_ZONE * window)
            path.append(cam)
        if len(path) > 4:                               # soften starts and stops
            kernel = np.array([1, 2, 3, 2, 1], np.float32) / 9
            padded = np.pad(np.array(path, np.float32), 2, mode="edge")
            path = list(np.convolve(padded, kernel, mode="valid"))
        lo, hi = window / 2, 1 - window / 2
        centre[a:b] = [min(hi, max(lo, float(c))) for c in path]
        last_shot_centre = centre[b - 1]
    return centre, starts[:-1]


def face_track(clip, cache):
    """{"width", "height", "crop_w", "xs": [crop x in pixels per sample], "cuts": [...]} for a
    9:16 window over `clip`, made once (cached in `cache`). None when the video is not wider
    than 9:16 or faces cannot be looked for."""
    width, height, duration = video_info(clip)
    crop_w = int(height * 9 / 16) // 2 * 2
    if crop_w >= width - 2:
        return None
    stamp = f"{Path(clip).stat().st_mtime:.0f}-{Path(clip).stat().st_size}-{VERSION}"
    try:
        old = json.loads(Path(cache).read_text(encoding="utf-8"))
        if old.get("stamp") == stamp:
            return old
    except (OSError, ValueError):
        pass
    if not MODEL.exists():
        log.warning("Face model missing (%s): cropping the middle instead", MODEL)
        return None
    try:
        import cv2  # noqa: F401
    except ImportError:
        log.warning("OpenCV is not installed (pip install opencv-python-headless): cropping the middle instead")
        return None
    log.info("Finding faces to follow (%d x %d, %.0f s)...", width, height, duration)
    samples = detect(clip, width, height)
    with_face = sum(1 for f, _ in samples if f)
    centre, cuts = track(samples, crop_w / width)
    xs = [int(round(c * width - crop_w / 2)) for c in centre]
    xs = [min(width - crop_w, max(0, x)) // 2 * 2 for x in xs]
    data = {"stamp": stamp, "width": width, "height": height, "crop_w": crop_w, "fps": SAMPLE_FPS,
            "xs": xs, "cuts": cuts, "faces_seen": round(with_face / max(1, len(samples)), 2)}
    Path(cache).write_text(json.dumps(data), encoding="utf-8")
    log.info("Faces in %d%% of the clip; %d shot(s)", round(100 * data["faces_seen"]), len(cuts))
    return data


def commands(data):
    """sendcmd lines that move the crop: straight lines between samples, a jump at each cut."""
    xs, fps = data["xs"], data["fps"]
    cuts = set(data["cuts"])
    lines = []
    total = len(xs) / fps
    steps = int(total * CMD_FPS) + 1
    for k in range(steps):
        t = k / CMD_FPS
        pos = t * fps - 0.5                          # sample i shows the frame at (i + 0.5) / fps
        i = max(0, min(len(xs) - 1, int(np.floor(pos))))
        j = min(len(xs) - 1, i + 1)
        frac = min(1.0, max(0.0, pos - i))
        x = xs[i] if j in cuts or j == i else xs[i] + (xs[j] - xs[i]) * frac
        if j in cuts and frac >= 0.5:
            x = xs[j]
        lines.append(f"{t:.3f} crop@face x {int(round(x)) // 2 * 2};")
    return "\n".join(lines) + "\n"


def crop_filter(clip, video, folder, n, out_w=1080, out_h=1920):
    """The ffmpeg filter for a face-following 9:16 crop of `video` (run with cwd=folder), or None
    to use the plain middle crop. Faces are tracked on `clip` (the clip itself; `video` may be its
    dub, same pictures on the same clock, maybe another size). Writes face_<n>.json and .cmd."""
    folder = Path(folder)
    data = face_track(clip, folder / f"face_{n}.json")
    if not data:
        return None
    width, height, _ = video_info(video)
    if (width, height) != (data["width"], data["height"]):
        k = height / data["height"]
        crop_w = int(height * 9 / 16) // 2 * 2
        if crop_w >= width - 2:
            return None
        xs = [min(width - crop_w, max(0, int(round((x + data["crop_w"] / 2) * k - crop_w / 2)))) for x in data["xs"]]
        data = {**data, "width": width, "height": height, "crop_w": crop_w, "xs": xs}
    (folder / f"face_{n}.cmd").write_text(commands(data), encoding="utf-8")
    return (f"sendcmd=f=face_{n}.cmd,crop@face=w={data['crop_w']}:h={data['height']}:x={data['xs'][0]}:y=0,"
            f"scale={out_w}:{out_h}:flags=lanczos,setsar=1")
