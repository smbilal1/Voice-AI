// Rough syllable count for Urdu, Hindi or English text, and how well a line fits
// the actor's timing. Mirrors syllables() / target_seconds() in dubbing/dub.py.

const URDU_VOWEL_LETTERS = new Set('اآأإوؤیيىےۓئ');
const URDU_SILENT = new Set('ھںءـ');
const isLetter = (c) => /\p{L}/u.test(c);

function wordSyllables(word) {
  const digits = (word.match(/\p{Nd}/gu) || []).length;
  if (digits) return 2 * digits; // numbers are read out: ~2 syllables per digit
  if (/[a-zA-Z]/.test(word)) {
    const w = word.toLowerCase().replace(/[^a-z]/g, '');
    let n = (w.match(/[aeiouy]+/g) || []).length;
    if (w.endsWith('e') && !w.endsWith('le') && !w.endsWith('ee') && n > 1) n -= 1;
    return Math.max(1, n);
  }
  if (/[ऀ-ॿ]/.test(word)) {
    let n = 0;
    for (let i = 0; i < word.length; i++) {
      const c = word[i];
      if ((c >= 'ऄ' && c <= 'औ') || (c >= 'क' && c <= 'ह' && word[i + 1] !== '्')) n++;
    }
    return Math.max(1, n - (n > 2 ? 1 : 0));
  }
  let vowels = 0;
  let consonants = 0;
  for (const c of word) {
    if (URDU_VOWEL_LETTERS.has(c)) vowels++;
    else if (isLetter(c) && !URDU_SILENT.has(c)) consonants++;
  }
  return vowels + consonants ? Math.max(1, (consonants + vowels) / 2) : 0;
}

export function countSyllables(text) {
  const words = (text || '').match(/[^\s.,!?؟،۔:;"'()[\]\-–—…]+/g) || [];
  return Math.round(words.filter((w) => /[\p{L}\p{Nd}]/u.test(w)).reduce((s, w) => s + wordSyllables(w), 0));
}

// How a line's text fits the time the actor took.
// line: { seconds, slot, rate } from the API; timing: { faster, slower, max_speedup }.
export function lineFit(text, line, timing) {
  const { faster = 1.2, slower = 1.25, max_speedup: maxSpeedup = 1.3 } = timing || {};
  const syl = countSyllables(text);
  const rate = line.rate || 5;
  const lo = Math.max(1, Math.ceil((line.seconds * rate) / slower)); // fewer: finishes early
  const hi = Math.max(lo, Math.floor(line.seconds * rate * faster)); // more: runs into the pause after
  const max = Math.max(hi, Math.floor(line.slot * rate * maxSpeedup)); // more: rushed or overlaps
  let status;
  if (!syl) status = 'empty';
  else if (syl > max) status = 'long';
  else if (syl > hi) status = 'tight';
  else if (syl < lo) status = 'short';
  else status = 'ok';
  return { syl, lo, hi, max, status };
}
