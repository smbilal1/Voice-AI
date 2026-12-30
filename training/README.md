# Training data

One folder per video, each holding the video and its captions:

```
training/
  dar-e-nijaat_i-hate-you/
    video.mp4          the video
    video.srt          captions: Urdu in Urdu script, English kept in English (as spoken)
    video.roman.srt    the same captions in Roman Urdu
```

Name each folder `<drama>_<clip>` in lowercase with dashes (no spaces or emoji).
Captions must match the audio word for word: they are the "correct answer" when training.

Note: video and caption files (`*.mp4`, `*.srt`) are not pushed to GitHub (see `.gitignore`).
