# To be implemented: "four opinions + judge" listening

Status: tried by hand for the captions of `training/dar-e-nijaat_i-hate-you/` (Dec 2026), where it
gave near-perfect mixed Urdu/English captions. Not yet in the dubbing app.

Prototype: [tools/make_captions_prototype.py](tools/make_captions_prototype.py). Its `OVERRIDES`
and `TEXT_FIXES` were written by hand for that one video, so remove them before reusing the script.

## Why

The dubbing app's listening step (`hear_lines` / `openai_hear` in `dubbing/dub.py`) asks ChatGPT to
listen to each line once. A single listen is hit and miss: in a test it turned "Put that down" into
"خود ڈر جاؤ" and "I appreciate the sentiment" into "…that sincerely". Mistakes in the Urdu text
lead to a wrong translation, wrong word times and wrong pauses.

Two traps found on the way (both already fixed in `dub.py`):
- Given Whisper's text (per line, or the whole script "for names"), the audio model copies it,
  mistakes and all.
- With several clips in one request, its answers slide onto the wrong lines.
  Fix: one clip per request.

## The approach

1. **Longer passages.** Join nearby lines (gap < 1.2 s) into passages of up to ~25 s, so
   sentences Whisper split ("میں" | "نے کب کہا…") are heard whole.
2. **Four opinions per passage**, made in parallel:
   - Whisper (the Urdu model)
   - `gpt-audio-1.5` listening on its own, with no other text shown
   - `gpt-4o-transcribe`
   - `gpt-transcribe` (sometimes writes Hindi script, but is still useful for the sound)

   Each makes different mistakes; where three agree, the odd one out is usually wrong.
3. **Judge.** `gpt-audio-1.5` listens to the passage again with the four transcripts beside it,
   and writes the final words: Urdu in Urdu script, English in Latin letters, with the
   punctuation the voice gives, plus each word in Roman Urdu.
4. **Names.** The user types the cast or character names when uploading (e.g. "Zaryab,
   Abubakar"). They go into the judge prompt, and known mishearings are mapped to one spelling.
5. **Word times.** The forced aligner (`align_words`, MMS) times every word. Then:
   - pauses (`find_parts`) come from these times;
   - for captions, cues are cut at pauses of 0.4 s or more and at sentence ends, at most two
     lines of ~40 characters, with no word left alone.
6. **Back to lines.** Map the judged words back onto the app's lines using the word times, so
   speakers, parts and dubbing keep working per line.
7. **Review, not guess.** Where the four transcripts disagree a lot, mark the line on the page
   ("check this line") so the user checks only those few lines.

## Cost and time (8.5-minute drama clip, 42 passages)

- About 170 API calls (4 per passage), 2–3 minutes in parallel, probably well under $1.
- Forced alignment: about 1.5 minutes on a T4.

## Things to watch

- **Lines with no speech:** keep the guard that keeps Whisper's text when the judge's answer is
  far shorter (it may have missed speech).
- **Quran recitation and songs:** the judge recognised Surah Ar-Ra'd 13:27–29 correctly. Mark
  such lines so they are not dubbed (song / recitation).
- **Repeated scenes** (teaser + full scene): comparing the two showings fixed several lines by
  hand. That could be automated later by matching repeated passages.
- **Caption files:** right-to-left marks (U+200F) around Urdu lines; mostly-English lines stay
  left to right.
