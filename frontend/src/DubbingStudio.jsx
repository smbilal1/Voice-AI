import React, { useEffect, useRef, useState } from 'react';
import {
  Upload,
  Film,
  Music,
  Subtitles,
  Sparkles,
  Download,
  CheckCircle2,
  AlertCircle,
  RefreshCw,
  Circle,
  FileText,
  User,
  Timer,
  Wand2,
  Undo2,
  Scissors,
  Users,
  Play,
  Pause,
  Mic,
} from 'lucide-react';
import { lineFit } from './syllables';

// Languages the studio dubs between. `dir`/`font` style the subtitle boxes.
const LANGS = {
  en: { name: 'English', native: 'English', dir: 'ltr' },
  ur: { name: 'Urdu', native: 'اردو', dir: 'rtl' },
};
const DIRECTIONS = [
  { id: 'en-ur', source: 'en', target: 'ur', label: 'English → Urdu' },
  { id: 'ur-en', source: 'ur', target: 'en', label: 'Urdu → English' },
];

const STAGE_LABELS = {
  download: 'Downloading the video from the link…',
  queued: 'Waiting for the previous job to finish…',
  prepare: 'Converting to MP3 and separating voices from music…',
  transcribe: 'Transcribing the {source} dialogue…',
  diarize: 'Finding lines where two people talk…',
  'import-subs': 'Reading your subtitle file…',
  translate: 'Writing {target} subtitles…',
  synth: 'Generating {target} voices…',
  effects: 'Stretching and stressing words like the actor…',
  check: 'Checking every generated line…',
  mix: 'Mixing voices with music and building the video…',
};

// Uploaded subtitles skip transcription. For an English video the translate stage then only
// converts Urdu script for the voice model, offline; for an Urdu video it writes the English.
const uploadSteps = (job) => [...(job.link ? ['download'] : []), ...uploadStepsAfter(job)];
const uploadStepsAfter = (job) =>
  job.subtitle_file ? ['prepare', 'diarize', 'import-subs', 'translate'] : ['prepare', 'diarize', 'transcribe', 'translate'];
const GENERATE_STEPS = ['translate', 'synth', 'effects', 'check', 'mix'];

const stageLabel = (step, job, phase) => {
  if (step === 'translate' && phase === 'generate') return 'Preparing edited lines for the voice model…';
  if (step === 'translate' && job.subtitle_file && (job.target || 'ur') === 'ur') return 'Preparing your subtitles for the voice model (offline)…';
  return STAGE_LABELS[step]
    .replace('{source}', LANGS[job.source || 'en'].name)
    .replace('{target}', LANGS[job.target || 'ur'].name);
};

// Text box props for a language: direction, and the Nastaliq font for Urdu.
const textProps = (lang) => ({ dir: LANGS[lang].dir, lang, className: lang === 'ur' ? 'is-urdu' : '' });

// The same for a given text: Urdu spoken lines can be written in Hindi script
// (e.g. ElevenLabs transcripts) or English letters, which read left to right.
const textPropsFor = (text, lang) => {
  if (/[\u0900-\u097F]/.test(text)) return { dir: 'ltr', lang: 'hi', className: '' };
  if (lang === 'ur' && !/[\u0600-\u06FF\u0750-\u077F]/.test(text)) return { dir: 'ltr', lang: 'en', className: '' };
  return textProps(lang);
};

const FIT_LABELS = {
  ok: 'fits',
  short: 'short: ends early',
  tight: 'a bit long: uses the pause after',
  long: 'too long: shorten it',
  empty: '',
};

// Seconds per line on this PC's CPU, for the progress estimate.
const SECONDS_PER_LINE = { omnivoice: 65, xtts: 30 };

function FitMeter({ text, line, timing, onFit, onUndo, fitting, disabled }) {
  if (!line.seconds) return null;
  const fit = lineFit(text, line, timing);
  return (
    <div className={`dub-fit ${fit.status}`}>
      <Timer size={13} />
      <span>
        Actor {line.seconds.toFixed(1)} s · aim for {fit.lo}–{fit.hi} syllables · yours ≈ {fit.syl}
      </span>
      {fit.status !== 'empty' && <span className="dub-fit-tag">{FIT_LABELS[fit.status]}</span>}
      {['long', 'tight', 'short'].includes(fit.status) && (
        <button className="dub-fit-btn" onClick={onFit} disabled={disabled || fitting} title="Rewrite this line with the AI to fit the timing">
          {fitting ? <RefreshCw size={12} className="spin-icon" /> : <Wand2 size={12} />} Fit
        </button>
      )}
      {onUndo && (
        <button className="dub-fit-btn" onClick={onUndo} disabled={disabled} title="Back to the text before Fit">
          <Undo2 size={12} /> Undo
        </button>
      )}
    </div>
  );
}

// A line where the actor pauses: one box per part, each spoken exactly where the actor's part
// starts, with the actor's pause between them. Each box shows its part's time and its own fit.
const secs = (t) => `${t.toFixed(2)} s`;
function PiecesEditor({ line, pieces, preview, timing, inputProps, disabled, onChange }) {
  const parts = line.parts;
  return (
    <div className="dub-pieces">
      {parts.map(([s, e], k) => {
        const next = k + 1 < parts.length ? parts[k + 1][0] : line.start + (line.slot || line.end - line.start);
        const fit = lineFit(pieces[k], { rate: line.rate, seconds: e - s, slot: next - s }, timing);
        return (
          <div key={k}>
            <div className={`dub-piece-head dub-fit ${fit.status}`}>
              <span>
                Part {k + 1} · {formatTime(s)} · actor {secs(e - s)} · aim {fit.lo}–{fit.hi} syllables · yours ≈ {fit.syl}
              </span>
              {fit.status !== 'empty' && <span className="dub-fit-tag">{FIT_LABELS[fit.status]}</span>}
            </div>
            <textarea
              {...inputProps}
              className={`${inputProps.className || ''} dub-piece`}
              rows={1}
              value={pieces[k]}
              disabled={disabled}
              onChange={(ev) => onChange(pieces.map((p, i) => (i === k ? ev.target.value.replace(/\|/g, '') : p)))}
            />
            {k + 1 < parts.length && (
              <div className="dub-pause" title="The actor's pause: the dub is silent here too">
                pause {secs(parts[k + 1][0] - e)}
              </div>
            )}
          </div>
        );
      })}
      {preview && (
        <div className="dub-pause" title="This text was written before the line was cut into parts">
          Cut by length for now: Generate cuts it again by meaning, unless you edit a part.
        </div>
      )}
    </div>
  );
}

// Browser storage can be blocked (private windows); the page works without it.
const LAST_JOB_KEY = 'dub.lastJob';
const DRAFT_KEY = 'dub.draft.';
const store = {
  get: (k) => {
    try {
      return localStorage.getItem(k);
    } catch {
      return null;
    }
  },
  getJSON: (k) => {
    try {
      return JSON.parse(localStorage.getItem(k));
    } catch {
      return null;
    }
  },
  set: (k, v) => {
    try {
      localStorage.setItem(k, v);
    } catch {
      /* ignore */
    }
  },
};

// fetch() throws a bare "Failed to fetch" when no server answers at all.
const explain = (err) =>
  err instanceof TypeError
    ? 'Lost connection to the studio. Check that both server windows (port 3100 and 9001) are still open, then reload the page — your edits are kept.'
    : err.message;

const formatTime = (t) => {
  const m = Math.floor(t / 60);
  const s = Math.floor(t % 60);
  return `${m}:${s < 10 ? '0' : ''}${s}`;
};

function StepList({ steps, status, active, phase }) {
  const current = steps.indexOf(status.stage);
  return (
    <div className="dub-steps">
      {steps.map((step, i) => {
        const done = !active || current > i || (current === -1 && status.stage !== 'queued');
        const running = active && current === i;
        return (
          <div key={step} className={`dub-step ${done ? 'done' : ''} ${running ? 'running' : ''}`}>
            {running ? <RefreshCw size={15} className="spin-icon" /> : done ? <CheckCircle2 size={15} /> : <Circle size={15} />}
            <span>{stageLabel(step, status, phase)}</span>
          </div>
        );
      })}
    </div>
  );
}

// One shared player for the per-line Original / Dub buttons, so only one plays at a time.
const linePlayer = typeof Audio !== 'undefined' ? new Audio() : null;

function PlayButton({ src, label, playing, onPlay, title }) {
  return (
    <button className="dub-fit-btn" onClick={() => onPlay(src)} title={title}>
      {playing === src ? <Pause size={12} /> : <Play size={12} />} {label}
    </button>
  );
}

const LINE_STAGES = {
  queued: 'Waiting…',
  translate: 'Preparing…',
  synth: 'Generating voice…',
  effects: 'Adding word effects…',
  check: 'Checking…',
};

// Pick where to split a line: click the word that ends the first part.
function SplitPicker({ words, dir, roman, after, saving, onPick, onSplit, onCancel }) {
  return (
    <div className="dub-split">
      {roman && <div className="dub-roman">{roman}</div>}
      <div className="dub-split-hint">Click the last word of the first part:</div>
      <div className="dub-split-words" dir={dir}>
        {words.map((w, i) => (
          <React.Fragment key={i}>
            <button
              className={`dub-split-word ${after !== null && i < after ? 'first' : 'second'}`}
              disabled={saving || i === words.length - 1}
              onClick={() => onPick(i + 1)}
            >
              {w}
            </button>
            {after === i + 1 && <Scissors size={14} className="dub-split-mark" />}
          </React.Fragment>
        ))}
      </div>
      <div className="dub-split-actions">
        <button className="dub-fit-btn" disabled={saving || !after} onClick={onSplit}>
          {saving ? <RefreshCw size={12} className="spin-icon" /> : <Scissors size={12} />}
          {saving ? 'Splitting and translating…' : 'Split here'}
        </button>
        <button className="dub-fit-btn" disabled={saving} onClick={onCancel}>
          Cancel
        </button>
      </div>
    </div>
  );
}

// Sounds OmniVoice can make before a line (its [tag] names). Not part of the text, so
// the timing meter, the check and the subtitles ignore them.
const SOUND_TAGS = [
  ['', 'No sound'],
  ['laughter', 'Laugh'],
  ['sigh', 'Sigh'],
  ['dissatisfaction-hnn', 'Hmph (annoyed)'],
  ['surprise-oh', 'Oh! (surprised)'],
  ['surprise-ah', 'Ah! (surprised)'],
  ['question-en', 'Huh? (asking)'],
  ['question-ah', 'Ah? (asking)'],
  ['question-oh', 'Oh? (asking)'],
  ['confirmation-en', 'Mm-hm (agreeing)'],
];

// English accents (OmniVoice). All but "actor" re-voice each line from its own English take
// (clear pronunciation in the actor's voice); the named ones also ask for that accent.
const ACCENTS = [
  ['british', 'British'],
  ['american', 'American'],
  ['australian', 'Australian'],
  ['canadian', 'Canadian'],
  ['indian', 'Indian'],
  ['chinese', 'Chinese'],
  ['korean', 'Korean'],
  ['japanese', 'Japanese'],
  ['russian', 'Russian'],
  ['portuguese', 'Portuguese'],
  ['clear', 'Clear English (no accent)'],
  ['actor', "Actor's own accent"],
];
const accentName = (value) => (ACCENTS.find(([v]) => v === value) || [value, value])[1];

export default function DubbingStudio() {
  const [job, setJob] = useState(null);
  const [edits, setEdits] = useState({});
  const [speakerEdits, setSpeakerEdits] = useState({});
  const [tagEdits, setTagEdits] = useState({}); // id -> sound tag ('' = none)
  const [accentEdits, setAccentEdits] = useState({}); // id -> accent ('' = the job's accent)
  const [keepEdits, setKeepEdits] = useState({}); // id -> true: removed from the dub (the original plays)
  const [fitting, setFitting] = useState([]); // line ids the AI is rewriting
  const [fitUndo, setFitUndo] = useState({}); // id -> text before Fit
  const [fitStyle, setFitStyle] = useState('');
  const [fitNote, setFitNote] = useState(null);
  const [splitting, setSplitting] = useState(null); // { id, after, saving } while picking a split point
  const [uploading, setUploading] = useState(false);
  const [errorMsg, setErrorMsg] = useState(null);
  const [subsMode, setSubsMode] = useState('auto'); // 'auto' (Google Translate) | 'upload' (your own file)
  const [subsFile, setSubsFile] = useState(null);
  const [link, setLink] = useState(''); // a YouTube (or other) video link instead of a file
  // Which AI writes the dub lines: ChatGPT falls back to Gemini, then Google Translate.
  const [ai, setAi] = useState(() => store.get('dub.ai2') || 'openai');
  // Gaming streams: dub only the streamer; game and other voices keep their original sound.
  const [streamerOnly, setStreamerOnly] = useState(() => store.get('dub.streamerOnly') === 'on');
  const [streamerBusy, setStreamerBusy] = useState(false);
  const [voiceModel, setVoiceModel] = useState('omnivoice');
  // Stretch ~words~ and stress *words* like the actor did (can be switched off to compare).
  const [wordEffects, setWordEffects] = useState(() => store.get('dub.wordEffects') !== 'off');
  const [turns, setTurns] = useState(() => store.get('dub.turns') !== 'off');
  // The job's English accent (one of ACCENTS); each line can pick its own.
  const [accent, setAccent] = useState(() => {
    const saved = store.get('dub.accent3');
    return ACCENTS.some(([v]) => v === saved) ? saved : 'actor';
  });
  const [direction, setDirection] = useState(() => store.get('dub.direction') || 'en-ur');
  const pollRef = useRef(null);
  const [playing, setPlaying] = useState(null); // src of the line audio playing now

  useEffect(() => {
    if (!linePlayer) return undefined;
    const stop = () => setPlaying(null);
    linePlayer.addEventListener('ended', stop);
    linePlayer.addEventListener('pause', stop);
    return () => {
      linePlayer.removeEventListener('ended', stop);
      linePlayer.removeEventListener('pause', stop);
      linePlayer.pause();
    };
  }, []);

  const playLine = (src) => {
    if (!linePlayer) return;
    if (playing === src) {
      linePlayer.pause();
      return;
    }
    linePlayer.src = src;
    linePlayer.play().then(() => setPlaying(src)).catch(() => setPlaying(null));
  };

  const busy = job && ['processing', 'generating'].includes(job.state);

  // Open a job (the last one after a page reload, or one from "Previous jobs"), with its unsaved edits.
  const openJob = (id) => {
    if (!id) return;
    fetch(`/dub/jobs/${id}`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!data) return;
        linePlayer?.pause();
        setErrorMsg(null);
        setFitNote(null);
        setSplitting(null);
        const draft = store.getJSON(`${DRAFT_KEY}${id}`) || {};
        setEdits(draft.edits || {});
        setSpeakerEdits(draft.speakerEdits || {});
        setTagEdits(draft.tagEdits || {});
        setAccentEdits(draft.accentEdits || {});
        setKeepEdits(draft.keepEdits || {});
        setFitUndo(draft.fitUndo || {});
        setJob(data);
      })
      .catch(() => {});
  };

  useEffect(() => {
    openJob(store.get(LAST_JOB_KEY));
  }, []);

  // Every job on the server: a new link (Colab) starts without a last job, so they can be reopened.
  const [pastJobs, setPastJobs] = useState([]);
  useEffect(() => {
    fetch('/dub/jobs')
      .then((res) => (res.ok ? res.json() : []))
      .then((data) => setPastJobs(Array.isArray(data) ? data : []))
      .catch(() => {});
  }, [job?.id, job?.state]);

  useEffect(() => {
    if (job?.id) store.set(LAST_JOB_KEY, job.id);
  }, [job?.id]);

  useEffect(() => {
    if (job?.id) store.set(`${DRAFT_KEY}${job.id}`, JSON.stringify({ edits, speakerEdits, tagEdits, accentEdits, keepEdits, fitUndo }));
  }, [job?.id, edits, speakerEdits, tagEdits, accentEdits, keepEdits, fitUndo]);

  // Poll the job while the backend is working on it.
  useEffect(() => {
    clearInterval(pollRef.current);
    if (!job || !busy) return undefined;
    pollRef.current = setInterval(() => {
      fetch(`/dub/jobs/${job.id}`)
        .then((res) => res.json())
        .then((data) => setJob(data))
        .catch(() => {});
    }, 2000);
    return () => clearInterval(pollRef.current);
  }, [job?.id, busy]);

  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    const formData = new FormData();
    formData.append('video', file);
    startJob(formData);
  };

  // A link: the server downloads the video, then carries on as with an upload.
  const handleLink = () => {
    if (!link.trim()) return;
    const formData = new FormData();
    formData.append('link', link.trim());
    startJob(formData);
  };

  const startJob = async (formData) => {
    setErrorMsg(null);
    setEdits({});
    setSpeakerEdits({});
    setTagEdits({});
    setAccentEdits({});
    setKeepEdits({});
    setFitUndo({});
    setFitNote(null);
    setJob(null);
    setUploading(true);
    formData.append('direction', direction);
    formData.append('ai', ai);
    if (streamerOnly) formData.append('streamer_only', 'true');
    if (subsMode === 'upload' && canUploadSubs) formData.append('subtitles', subsFile);
    try {
      const res = await fetch('/dub/jobs', { method: 'POST', body: formData });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Upload failed. Is the dubbing server running on port 9001?');
      setJob(data);
      if (formData.has('link')) setLink('');
    } catch (err) {
      setErrorMsg(explain(err));
    } finally {
      setUploading(false);
    }
  };

  // Ask the AI to rewrite lines so they fit the actor's timing. The results become
  // ordinary edits: nothing is saved until Generate, and each line can be undone.
  const handleFit = async (ids, whole = false) => {
    if (!ids.length) return;
    setErrorMsg(null);
    setFitNote(null);
    setFitting(ids);
    const textOf = (id) => {
      const l = lines.find((x) => x.id === id);
      return edits[id] ?? (l ? baseText(l) : '');
    };
    try {
      const res = await fetch(`/dub/jobs/${job.id}/fit`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ lines: ids.map((id) => ({ id, subtitle: textOf(id) })), instruction: fitStyle, ai, whole }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Could not reach the AI.');
      const results = data.results || {};
      const newEdits = {};
      const newUndo = {};
      let missed = 0;
      for (const [id, r] of Object.entries(results)) {
        if (!(id in fitUndo)) newUndo[id] = textOf(Number(id));
        newEdits[id] = r.roman || r.text;
        if (!r.fits) missed += 1;
      }
      setEdits((prev) => ({ ...prev, ...newEdits }));
      setFitUndo((prev) => ({ ...newUndo, ...prev }));
      const done = Object.keys(results).length;
      const missedText = missed
        ? ` ${missed} still ${missed === 1 ? 'does not' : 'do not'} fit: shorten by hand or press Fit again.`
        : '';
      setFitNote(
        whole
          ? `Rewrote ${done} line${done === 1 ? '' : 's'} as one scene, in natural speech. Read it through; Undo brings back a line.`
          : `Rewrote ${done} line${done === 1 ? '' : 's'}.${missedText} Check the meaning before generating.`,
      );
    } catch (err) {
      setErrorMsg(explain(err));
    } finally {
      setFitting([]);
    }
  };

  const rewriteWhole = async () => {
    const ids = lines.filter((l) => !keepsOriginal(l) && (l.english || '').trim()).map((l) => l.id);
    const chunks = [];
    let cur = [];
    for (const id of ids) {
      cur.push(id);
      const text = (lines.find((l) => l.id === id)?.english || '').trim();
      if ((cur.length >= 12 && /[.?!۔؟…]$/.test(text)) || cur.length >= 20) {
        chunks.push(cur);
        cur = [];
      }
    }
    if (cur.length) chunks.push(cur);
    for (const chunk of chunks) {
      // eslint-disable-next-line no-await-in-loop
      await handleFit(chunk, true);
    }
  };

  const setRemovedSubs = async (on) => {
    setErrorMsg(null);
    try {
      const res = await fetch(`/dub/jobs/${job.id}/removed-subs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ on }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Could not change the subtitles.');
      setJob(data);
    } catch (err) {
      setErrorMsg(explain(err));
    }
  };

  const setStreamer = async (body) => {
    setStreamerBusy(true);
    setErrorMsg(null);
    try {
      const res = await fetch(`/dub/jobs/${job.id}/streamer`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Could not change Streamer only.');
      setJob(data);
    } catch (err) {
      setErrorMsg(explain(err));
    } finally {
      setStreamerBusy(false);
    }
  };

  const undoFit = (id) => {
    setEdits({ ...edits, [id]: fitUndo[id] });
    const rest = { ...fitUndo };
    delete rest[id];
    setFitUndo(rest);
  };

  // Split a line in two (e.g. two people talking). The server translates both parts;
  // unsaved edits of that line are dropped since its text changes.
  const handleSplit = async () => {
    const { id, after } = splitting;
    setErrorMsg(null);
    setSplitting({ ...splitting, saving: true });
    try {
      const res = await fetch(`/dub/jobs/${job.id}/split`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id, after }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Could not split the line.');
      const drop = (obj) => {
        const rest = { ...obj };
        delete rest[id];
        return rest;
      };
      setEdits(drop(edits));
      setSpeakerEdits(drop(speakerEdits));
      setTagEdits(drop(tagEdits));
      setAccentEdits(drop(accentEdits));
      setKeepEdits(drop(keepEdits));
      setFitUndo(drop(fitUndo));
      setJob(data);
      setSplitting(null);
    } catch (err) {
      setErrorMsg(explain(err));
      setSplitting({ id, after });
    }
  };

  // "Dub this line": generate, add effects to and check just one line (no final video),
  // so lines can be tried one at a time. Its unsaved text edit is saved with it.
  const handleDubLine = async (id) => {
    setErrorMsg(null);
    linePlayer?.pause();
    const body = {
      edits:
        id in edits || id in tagEdits || id in accentEdits || id in keepEdits
          ? [{
              id,
              ...(id in edits ? subEdit(edits[id]) : {}),
              ...(id in tagEdits ? { tag: tagEdits[id] } : {}),
              ...(id in accentEdits ? { accent: accentEdits[id] } : {}),
              ...(id in keepEdits ? { keep: keepEdits[id] } : {}),
            }]
          : [],
      lines: [id],
      voice_model: chosenModel,
      word_effects: wordEffects,
      turns,
      ai,
      accent,
    };
    try {
      const res = await fetch(`/dub/jobs/${job.id}/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Could not start dubbing this line.');
      const drop = (obj) => {
        const rest = { ...obj };
        delete rest[id];
        return rest;
      };
      setEdits(drop(edits));
      setTagEdits(drop(tagEdits));
      setAccentEdits(drop(accentEdits));
      setKeepEdits(drop(keepEdits));
      setFitUndo(drop(fitUndo));
      setJob(data);
    } catch (err) {
      setErrorMsg(explain(err));
    }
  };

  const handleGenerate = async () => {
    setErrorMsg(null);
    const ids = new Set([...Object.keys(edits), ...Object.keys(speakerEdits), ...Object.keys(tagEdits),
      ...Object.keys(accentEdits), ...Object.keys(keepEdits)]);
    const body = {
      edits: [...ids].map((id) => ({
        id: Number(id),
        ...(id in edits ? subEdit(edits[id]) : {}),
        ...(id in speakerEdits ? { speaker: speakerEdits[id] } : {}),
        ...(id in tagEdits ? { tag: tagEdits[id] } : {}),
        ...(id in accentEdits ? { accent: accentEdits[id] } : {}),
        ...(id in keepEdits ? { keep: keepEdits[id] } : {}),
      })),
      voice_model: chosenModel,
      word_effects: wordEffects,
      turns,
      ai,
      accent,
    };
    try {
      const res = await fetch(`/dub/jobs/${job.id}/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Could not start generation.');
      setEdits({});
      setSpeakerEdits({});
      setTagEdits({});
      setAccentEdits({});
      setKeepEdits({});
      setFitUndo({});
      setFitNote(null);
      setJob(data);
    } catch (err) {
      setErrorMsg(explain(err));
    }
  };

  // Before a job exists, the chosen direction decides the languages; after, the job does.
  const dir = DIRECTIONS.find((x) => x.id === direction) || DIRECTIONS[0];
  const source = job?.source || dir.source;
  const target = job?.target || dir.target;
  const S = LANGS[source];
  const T = LANGS[target];
  const canUploadSubs = true; // English video: Urdu to say; Urdu video: a transcript (e.g. from ElevenLabs)
  const needsSubsFile = subsMode === 'upload' && canUploadSubs && !subsFile;
  const voiceModels = job?.voice_models || ['xtts'];
  const chosenModel = voiceModels.includes(voiceModel) ? voiceModel : voiceModels[0];
  const accentUsed = job?.accent_used || (job?.voice_model_used ? 'actor' : null);
  const switchingModel = (job?.voice_model_used && job.voice_model_used !== chosenModel)
    || (target === 'en' && chosenModel === 'omnivoice' && accentUsed && accentUsed !== accent);
  const videoDisabled = busy || uploading || needsSubsFile;
  const files = job?.files || {};
  const lines = job?.lines || [];
  const hasSubtitles = lines.length > 0;
  const rejected = lines.filter((l) => l.check && !l.check.ok).length;
  const speakerOf = (line) => speakerEdits[line.id] ?? line.speaker ?? '';
  const speakers = [...new Set(lines.map(speakerOf).map((x) => x.trim()).filter(Boolean))].sort();
  const tagOf = (line) => tagEdits[line.id] ?? line.tag ?? '';
  const accentOf = (line) => accentEdits[line.id] ?? line.accent ?? '';
  // Urdu dub lines are read and typed in Roman Urdu (the server writes the Urdu script the voice
  // reads). Lines without a Roman version yet stay in Urdu script.
  const romanEdit = (line) => target === 'ur' && !!line.subtitle_roman_edit;
  const baseText = (line) => (romanEdit(line) ? line.subtitle_roman_edit : line.subtitle);
  // A line where the actor pauses, as one text per part (null: shown as one box). The server
  // keeps the parts joined with " | " (a text not cut yet comes cut by length, as a preview).
  const piecesOf = (line) => {
    const n = line.parts?.length || 0;
    if (n < 2) return null;
    const edit = edits[line.id];
    if (edit != null) {
      if (edit.split(' | ').length === n) return edit.split(' | ');
      const loose = edit.split('|').map((x) => x.trim());
      return loose.length === n ? loose : null;
    }
    if (romanEdit(line)) {
      const cut = baseText(line).split('|').map((x) => x.trim());
      return cut.length === n ? cut : null;
    }
    return line.pieces?.length === n ? line.pieces : null;
  };
  const subEdit = (text) =>
    target === 'ur' && !/[\u0600-\u06ff]/.test(text) ? { subtitle_roman: text } : { subtitle: text };
  // "Remove from dub": the actor's dub is left out and the original video plays.
  const removedOf = (line) => keepEdits[line.id] ?? !!line.keep;
  // Only a line the actor said in English may keep the original voice (as the server decides).
  const originalEnglish = (line) =>
    source === 'en' || (/[A-Za-z]/.test(line.english || '') && !/[؀-ۿऀ-ॿ]/.test(line.english || ''));
  // "song" in the Who? box: singing in the video, never dubbed (the original plays).
  const isSong = (line) => speakerOf(line).trim().toLowerCase() === 'song';
  const keepsOriginal = (line) =>
    removedOf(line) || isSong(line) ||
    (originalEnglish(line) &&
      (speakerOf(line).trim().toLowerCase() === 'skip' || (!!line.subtitle.trim() && line.subtitle.trim() === (line.english || '').trim())));
  const hasEdits = Object.keys(edits).length + Object.keys(speakerEdits).length + Object.keys(tagEdits).length
    + Object.keys(accentEdits).length + Object.keys(keepEdits).length > 0;
  // Lines being dubbed one at a time ("Dub this line"), not a full Generate.
  const lineRun = job?.state === 'generating' ? job.line_run || [] : [];
  const longIds = lines
    .filter((l) => !keepsOriginal(l) && l.seconds && l.subtitle !== l.english)
    // English dubs should take as long as the actor did, so "tight" lines (that would run
    // past the actor's timing) are refit too; Urdu dubs may run into the pause after.
    .filter((l) => {
      const text = edits[l.id] ?? baseText(l);
      const status = lineFit(text, l, job?.timing).status;
      return status === 'long' || (target === 'en' && status === 'tight');
    })
    .map((l) => l.id);
  // Cache-bust media after each run so the browser doesn't replay an old file.
  const v = job?.updated ? `?v=${Math.floor(job.updated)}` : '';

  return (
    <>
      {(errorMsg || job?.state === 'error') && (
        <div className="error-banner">
          <AlertCircle size={20} />
          <span>{errorMsg || job.error}</span>
        </div>
      )}

      <div className="studio-grid">
        {/* Step 1: Upload */}
        <div className="card">
          <div className="card-header">
            <span className="step-tag">Step 1</span>
            <span className="card-title">
              <Film size={18} color="#818cf8" />
              Upload Video
            </span>
          </div>

          <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
            Upload a video (any length; longer videos take longer). It is converted to MP3, then {LANGS[dir.target].name} subtitles are
            written automatically{canUploadSubs ? ' or taken from your own subtitle file' : ''}.
          </p>

          {pastJobs.length > 0 && (
            <div className="form-group">
              <label className="form-label">
                <span>Previous jobs</span>
              </label>
              <select
                className="dub-speaker dub-past-jobs"
                value={pastJobs.some((x) => x.id === job?.id) ? job.id : ''}
                disabled={uploading}
                onChange={(e) => openJob(e.target.value)}
              >
                <option value="">Open a previous job…</option>
                {pastJobs.map((x) => (
                  <option key={x.id} value={x.id}>
                    {`${x.filename} · ${
                      x.state === 'done' ? 'dubbed'
                        : x.state === 'ready' ? (x.generated ? 'edited, not rebuilt' : 'subtitles ready')
                        : x.state === 'error' ? 'stopped with an error'
                        : 'working…'
                    }${x.created ? ` · ${new Date(x.created * 1000).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })}` : ''}`}
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="form-group">
            <label className="form-label">
              <span>Dub direction</span>
            </label>
            <div className="input-tabs">
              {DIRECTIONS.map((x) => (
                <button
                  key={x.id}
                  className={`tab-btn ${direction === x.id ? 'active' : ''}`}
                  onClick={() => {
                    setDirection(x.id);
                    store.set('dub.direction', x.id);
                  }}
                  disabled={busy || uploading}
                >
                  {x.label}
                </button>
              ))}
            </div>
            {dir.source === 'ur' && (
              <p className="dub-note">
                The voices keep each speaker's sound, so the English will have their Pakistani accent.
              </p>
            )}
          </div>

          <div className="form-group">
            <label className="form-label">
              <span>AI that writes the dub lines</span>
            </label>
            <div className="input-tabs">
              {[
                ['openai', 'ChatGPT'],
                ['gemini', 'Gemini'],
              ].map(([id, label]) => (
                <button
                  key={id}
                  className={`tab-btn ${ai === id ? 'active' : ''}`}
                  onClick={() => {
                    setAi(id);
                    store.set('dub.ai2', id);
                  }}
                  disabled={uploading}
                >
                  {label}
                </button>
              ))}
            </div>
            <p className="dub-note">
              {ai === 'openai'
                ? 'ChatGPT listens to each Urdu line and fixes what Whisper misheard, then GPT-5.5 translates each line sized to the actor\'s syllables and timing (part by part where the actor pauses), with the whole video as context. If it is not available: Gemini, then Google Translate.'
                : 'Gemini translates each line sized to the actor\'s syllables and timing, with the whole video as context. If it is not available: Google Translate.'}
              {job?.engine && ['gemini', 'openai'].includes(job.engine) && ` This job: ${job.engine === 'openai' ? 'ChatGPT' : 'Gemini'}.`}
            </p>
          </div>

          <label className="dub-toggle">
            <input
              type="checkbox"
              checked={streamerOnly}
              disabled={uploading}
              onChange={(e) => {
                setStreamerOnly(e.target.checked);
                store.set('dub.streamerOnly', e.target.checked ? 'on' : 'off');
              }}
            />
            <span>
              <b>Streamer only</b> (gaming): game characters and other voices keep their original sound; only the
              streamer is dubbed. Needs speaker detection (HF_TOKEN).
            </span>
          </label>

          {canUploadSubs && (
          <div className="form-group">
            <label className="form-label">
              <span>{dir.source === 'ur' ? 'Urdu dialogue' : 'Urdu subtitles'}</span>
            </label>
            <div className="input-tabs">
              <button
                className={`tab-btn ${subsMode === 'auto' ? 'active' : ''}`}
                onClick={() => setSubsMode('auto')}
                disabled={busy || uploading}
              >
                <Sparkles size={16} /> {dir.source === 'ur' ? 'Auto (transcribe)' : 'Auto (AI translation)'}
              </button>
              <button
                className={`tab-btn ${subsMode === 'upload' ? 'active' : ''}`}
                onClick={() => setSubsMode('upload')}
                disabled={busy || uploading}
              >
                <FileText size={16} /> {dir.source === 'ur' ? 'Upload subtitle file' : 'Upload my subtitles'}
              </button>
            </div>

            {subsMode === 'auto' ? (
              <p className="dub-note">
                {dir.source === 'ur'
                  ? 'The Urdu dialogue is transcribed, then translated to English with each line sized to the actor\'s timing.'
                  : 'The English dialogue is transcribed, then translated online with each line sized to the actor\'s timing.'}
              </p>
            ) : (
              <>
                <input
                  type="file"
                  accept=".srt,.vtt"
                  id="subs-upload"
                  style={{ display: 'none' }}
                  onChange={(e) => {
                    setSubsFile(e.target.files?.[0] || null);
                    e.target.value = '';
                  }}
                  disabled={busy || uploading}
                />
                <label htmlFor="subs-upload" className="dub-subs-pick">
                  <FileText size={16} />
                  <span>
                    {subsFile
                      ? subsFile.name
                      : dir.source === 'ur'
                        ? 'Choose the .srt / .vtt of the dialogue (Hindi or Urdu script, e.g. from ElevenLabs)'
                        : 'Choose an Urdu or Hindi .srt / .vtt file'}
                  </span>
                </label>
                {dir.source === 'ur' ? (
                  <p className="dub-note">
                    Used instead of transcription, then translated to English. Sound labels like [music] are skipped,
                    lines starting with "-" are split per speaker, and [Speaker 0] tags fill in who speaks. You read
                    each line in Roman Urdu in Step 2.
                  </p>
                ) : (
                  <p className="dub-note">
                    Each subtitle line is spoken at its own timing. No transcription and no Google Translate: Urdu text
                    is prepared for the voice model offline. Hindi (Devanagari) subtitles are spoken exactly as written.
                  </p>
                )}
              </>
            )}
          </div>
          )}

          <div className="recorder-box" style={{ cursor: videoDisabled ? 'not-allowed' : 'pointer', opacity: needsSubsFile ? 0.5 : 1 }}>
            <input
              type="file"
              accept="video/*,audio/*,.ogg,.opus,.mp3,.m4a,.wav,.aac,.amr"
              id="video-upload"
              style={{ display: 'none' }}
              onChange={handleUpload}
              disabled={videoDisabled}
            />
            <label
              htmlFor="video-upload"
              style={{ cursor: 'inherit', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '0.75rem' }}
            >
              <div className="mic-circle-btn" style={{ width: '56px', height: '56px' }}>
                {uploading ? <div className="spinner"></div> : <Upload size={22} />}
              </div>
              <div>
                <p style={{ fontWeight: 600 }}>
                  {uploading ? 'Uploading…' : needsSubsFile ? 'Choose your subtitle file first' : job ? job.filename : 'Choose a video or audio file'}
                </p>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                  {job ? `${job.duration ? `${job.duration}s` : 'downloading…'} • click to upload a different file` : 'Video (MP4, MKV, MOV, WebM) or audio (MP3, WhatsApp voice note .ogg, M4A, WAV)'}
                </p>
              </div>
            </label>
          </div>

          <div className="link-row">
            <input
              className="text-input link-input"
              type="url"
              placeholder="Or paste a YouTube link"
              value={link}
              disabled={videoDisabled}
              onChange={(e) => setLink(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && handleLink()}
            />
            <button className="dub-fit-btn" onClick={handleLink} disabled={videoDisabled || !link.trim()}>
              <Download size={12} /> Get video
            </button>
          </div>
          <p className="dub-note">Use only videos you own or have permission to use. YouTube sometimes blocks downloads on Colab; then upload the file.</p>

          {job && job.state === 'processing' && (
            <>
              <StepList steps={uploadSteps(job)} status={job} active phase="upload" />
              {job.stage === 'queued' && <p className="dub-note">{STAGE_LABELS.queued}</p>}
            </>
          )}

          {files.original_mp3 && (
            <div className="form-group">
              <label className="form-label">
                <span><Music size={15} color="#818cf8" /> {job?.audio_only ? 'Original audio (MP3)' : 'Extracted MP3'}</span>
                <a href={files.original_mp3} download className="download-link">
                  <Download size={14} /> MP3
                </a>
              </label>
              <div className="audio-player-wrapper">
                <audio controls src={files.original_mp3} />
              </div>
            </div>
          )}

          {files.video && hasSubtitles && (
            <div className="form-group">
              <label className="form-label">
                <span><Subtitles size={15} color="#818cf8" /> Original video with {T.name} subtitles</span>
                {files.subtitles_srt && (
                  <a href={files.subtitles_srt} download className="download-link">
                    <Download size={14} /> .SRT
                  </a>
                )}
              </label>
              <video className="dub-video" controls src={files.video} key={`orig${v}`}>
                <track kind="subtitles" srcLang={target} label={T.native} src={`/dub/jobs/${job.id}/subtitles.vtt${v}`} default />
              </video>
            </div>
          )}
        </div>

        {/* Step 2: Subtitles & generate */}
        <div className="card">
          <div className="card-header">
            <span className="step-tag">Step 2</span>
            <span className="card-title">
              <Subtitles size={18} color="#818cf8" />
              {T.name} Subtitles
            </span>
          </div>

          {!hasSubtitles ? (
            <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
              {job?.state === 'processing'
                ? 'Subtitles appear here once transcription and translation finish.'
                : `Upload a video to get ${T.name} subtitles.`}
            </p>
          ) : (
            <>
              <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
                {job.subtitle_name ? `From your file ${job.subtitle_name}. ` : ''}
                Fix any line before generating. The meter under each line shows how many syllables fit the actor's
                timing. Use <b>Dub this line</b> to try one line at a time and compare it with <b>Original</b>; when
                you're happy, the Generate button below builds the final video from those lines.
              </p>
              <p className="dub-note">
                <User size={13} /> Type who speaks each line (e.g. Peter, MJ). Lines with the same name share one voice,
                so that character sounds the same all through the video. Type <b>skip</b> to keep the original voice (only for lines the actor said in English; other lines are always dubbed).
              </p>
              <div className="dub-fit-all">
                <input
                  className="text-input"
                  placeholder={
                    target === 'ur'
                      ? 'Optional style for Fit, e.g. casual Karachi Urdu, no Hindi words'
                      : 'Optional style for Fit, e.g. casual American English, keep it polite'
                  }
                  value={fitStyle}
                  onChange={(e) => setFitStyle(e.target.value)}
                  disabled={busy}
                />
                <button
                  className="dub-fit-btn big"
                  onClick={() => handleFit(longIds)}
                  disabled={busy || fitting.length > 0 || !longIds.length || !!splitting?.saving}
                  title="Rewrite every red line with the AI so it fits the actor's timing"
                >
                  {fitting.length > 1 ? <RefreshCw size={14} className="spin-icon" /> : <Wand2 size={14} />}
                  {longIds.length ? `Fit all long lines (${longIds.length})` : 'No long lines'}
                </button>
                <button
                  className="dub-fit-btn"
                  onClick={rewriteWhole}
                  disabled={busy || fitting.length > 0 || !lines.length || !!splitting?.saving}
                  title="Write the whole script again the way a native speaker would say it: each sentence as a whole (not line by line), then cut to the actor's timing. Every line can be undone."
                >
                  <Wand2 size={12} /> Rewrite whole script naturally
                </button>
              </div>
              {lines.some((l) => l.parts?.length > 1) && (
                <p className="dub-note">
                  Lines marked <b>parts</b> have pauses in the middle, found from the exact time of each word. They
                  get one box per part: each part is spoken exactly where the actor said it, with the actor's pause
                  between them. The voice still says the line in one take, so it sounds like one sentence.
                </p>
              )}
              {fitNote && <p className="dub-note">{fitNote}</p>}
              <datalist id="dub-speakers">
                {[...new Set([...speakers, 'skip', 'song'])].map((name) => (
                  <option key={name} value={name} />
                ))}
              </datalist>
              {(job.streamer?.on || job.voices_found) && (
                <div className="streamer-panel">
                  <label className="dub-toggle">
                    <input
                      type="checkbox"
                      checked={!!job.streamer?.on}
                      disabled={busy || streamerBusy}
                      onChange={(e) => setStreamer({ on: e.target.checked })}
                    />
                    <span>
                      <b>Streamer only</b>: game characters and other voices keep their original sound.
                      {streamerBusy && ' Working…'}
                    </span>
                  </label>
                  {job.streamer?.on && job.streamer?.error && <p className="dub-note">{job.streamer.error}</p>}
                  {job.streamer?.on && (job.streamer.speakers || []).length > 0 && (
                    <>
                      <div className="streamer-voices">
                        {job.streamer.speakers.slice(0, 6).map((sp, k) => (
                          <div key={sp.label} className={`streamer-voice ${sp.label === job.streamer.label ? 'on' : ''}`}>
                            <span>
                              <b>{sp.label === job.streamer.label ? 'Streamer' : `Voice ${k + 1}`}</b> ·{' '}
                              {Math.round(sp.share * 100)}% of the talk
                            </span>
                            {sp.sample && (
                              <PlayButton
                                src={`/dub/jobs/${job.id}/lines/${sp.sample}/original.wav`}
                                label="Sample"
                                playing={playing}
                                onPlay={playLine}
                                title="A line where only this voice speaks"
                              />
                            )}
                            {sp.label !== job.streamer.label && (
                              <button
                                className="dub-fit-btn"
                                disabled={busy || streamerBusy}
                                onClick={() => setStreamer({ on: true, label: sp.label })}
                              >
                                This is the streamer
                              </button>
                            )}
                          </div>
                        ))}
                      </div>
                      <p className="dub-note">
                        {lines.filter((l) => l.auto_kept).length} line(s) of other voices keep their original sound.
                        {lines.some((l) => l.voice_class === 'unsure' && !removedOf(l)) &&
                          ` ${lines.filter((l) => l.voice_class === 'unsure' && !removedOf(l)).length} line(s) marked "check" may be either: listen, then use Remove from dub or keep them.`}{' '}
                        Click Generate to update the video.
                      </p>
                    </>
                  )}
                </div>
              )}
              {lines.some(removedOf) && (
                <label className="dub-toggle">
                  <input
                    type="checkbox"
                    checked={!!job.subs_removed}
                    disabled={busy}
                    onChange={(e) => setRemovedSubs(e.target.checked)}
                  />
                  <span>
                    <b>Subtitles for removed lines too</b>: lines removed from the dub (the original voice plays) get
                    their subtitle as well. Off: no subtitle there.
                    {job.generated && ' The video\'s subtitles update at the next Generate / Build.'}
                  </span>
                </label>
              )}
              <div className="dub-lines">
                {lines.map((line) => (
                  <div key={line.id} className={`dub-line ${removedOf(line) ? 'removed' : ''}`}>
                    <div className="dub-line-meta">
                      <span className="dub-time">{formatTime(line.start)}</span>
                      <input
                        className="dub-speaker"
                        list="dub-speakers"
                        placeholder="Who?"
                        value={speakerOf(line)}
                        disabled={busy}
                        onChange={(e) => setSpeakerEdits({ ...speakerEdits, [line.id]: e.target.value })}
                      />
                      {chosenModel === 'omnivoice' &&
                        !keepsOriginal(line) && (
                        <select
                          className={`dub-speaker dub-tag ${tagOf(line) ? 'on' : ''}`}
                          value={tagOf(line)}
                          disabled={busy}
                          title="A sound the voice makes before the line (laugh, sigh, hmph…). It is not shown in the subtitles. Very short lines may have no room for it."
                          onChange={(e) => {
                            const value = e.target.value;
                            const rest = { ...tagEdits };
                            if (value === (line.tag || '')) delete rest[line.id];
                            else rest[line.id] = value;
                            setTagEdits(rest);
                          }}
                        >
                          {SOUND_TAGS.map(([value, label]) => (
                            <option key={value} value={value}>
                              {label}
                            </option>
                          ))}
                        </select>
                      )}
                      {chosenModel === 'omnivoice' && target === 'en' &&
                        !keepsOriginal(line) && (
                        <select
                          className={`dub-speaker dub-tag ${accentOf(line) ? 'on' : ''}`}
                          value={accentOf(line)}
                          disabled={busy}
                          title="The accent of this line. Default = the accent chosen below for the whole video."
                          onChange={(e) => {
                            const value = e.target.value;
                            const rest = { ...accentEdits };
                            if (value === (line.accent || '')) delete rest[line.id];
                            else rest[line.id] = value;
                            setAccentEdits(rest);
                          }}
                        >
                          <option value="">{`Accent: ${accentName(accent)} (default)`}</option>
                          {ACCENTS.map(([value, label]) => (
                            <option key={value} value={value}>
                              {label}
                            </option>
                          ))}
                        </select>
                      )}
                      {removedOf(line) && (
                        <span className="dub-check removed" title="This line is not dubbed: the original video plays here.">
                          {line.auto_kept && !(line.id in keepEdits) ? 'game voice: original plays' : 'removed: original plays'}
                        </span>
                      )}
                      {line.voice_class === 'unsure' && !removedOf(line) && (
                        <span
                          className="dub-check bad"
                          title="Streamer only: this line has the streamer and another voice (or is too short to tell). Listen to Original; if it is a game voice, use Remove from dub."
                        >
                          check: other voice?
                        </span>
                      )}
                      {line.check && !removedOf(line) && (
                        <span
                          className={`dub-check ${line.check.ok && !line.check.sound_off ? 'ok' : 'bad'}`}
                          title={line.check.heard ? `The voice was heard saying: ${line.check.heard}` : undefined}
                        >
                          {line.check.short
                            ? 'too short to check: listen'
                            : !line.check.ok
                            ? line.check.kept_dub
                              ? 'low match: listen'
                              : 'original kept'
                            : line.check.sound_off
                            ? 'sounds off: listen'
                            : `${Math.round(line.check.score * 100)}%`}
                        </span>
                      )}
                      {line.voices && (
                        <span
                          className="dub-check voices"
                          title={`A second voice is heard here (from ${formatTime(line.voices.second_at)}). If two people talk, split the line so each gets their own voice.`}
                        >
                          <Users size={11} /> 2 voices
                        </span>
                      )}
                      {line.parts?.length > 1 && (
                        <span
                          className="dub-check voices"
                          title={`The actor pauses inside this line: ${line.parts.length} parts, each spoken where the actor's part starts (${line.parts.map(([s]) => secs(s)).join(', ')}).`}
                        >
                          {line.parts.length} parts
                        </span>
                      )}
                      {line.effects?.map((e, i) => (
                        <span
                          key={i}
                          className="dub-check voices"
                          title={
                            e.kind === 'stretch'
                              ? `The actor draws out "${e.word}" (${e.ratio}x its normal length). The English word marked ~like this~ is stretched the same way.`
                              : `The actor says "${e.word}" with force. The English word marked *like this* is made louder.`
                          }
                        >
                          {e.kind === 'stretch' ? '〰' : '❗'} {e.word.replace(/[.,?!]/g, '')}
                        </span>
                      ))}
                    </div>
                    <div className="dub-line-body">
                      {splitting?.id === line.id ? (
                        <SplitPicker
                          words={(line.english || line.subtitle).split(/\s+/).filter(Boolean)}
                          dir={textPropsFor(line.english || line.subtitle, line.english ? source : target).dir}
                          roman={line.roman}
                          after={splitting.after}
                          saving={splitting.saving}
                          onPick={(after) => setSplitting({ id: line.id, after })}
                          onSplit={handleSplit}
                          onCancel={() => setSplitting(null)}
                        />
                      ) : (
                        <div className="dub-english-row">
                          {line.roman ? (
                            <div className="dub-english" dir="ltr" title={line.english}>
                              {line.roman}
                            </div>
                          ) : (
                            line.english && (
                              <div
                                {...textPropsFor(line.english, source)}
                                className={`dub-english ${textPropsFor(line.english, source).className}`}
                              >
                                {line.english}
                              </div>
                            )
                          )}
                          {(line.english || line.subtitle).trim().split(/\s+/).length > 1 && (
                            <button
                              className="dub-fit-btn"
                              disabled={busy || !!splitting || fitting.length > 0}
                              title="Split this line in two, e.g. when two people talk in it"
                              onClick={() => setSplitting({ id: line.id, after: line.voices?.split_after ?? null })}
                            >
                              <Scissors size={12} /> Split
                            </button>
                          )}
                        </div>
                      )}
                      {piecesOf(line) ? (
                        <PiecesEditor
                          line={line}
                          pieces={piecesOf(line)}
                          preview={line.pieces_preview && edits[line.id] == null}
                          timing={job.timing}
                          disabled={busy}
                          inputProps={{
                            ...(romanEdit(line) ? { dir: 'ltr', lang: 'ur-Latn' } : textProps(target)),
                            className: `text-input dub-urdu ${romanEdit(line) ? '' : textProps(target).className}`,
                          }}
                          onChange={(pieces) => setEdits({ ...edits, [line.id]: pieces.join(' | ') })}
                        />
                      ) : (
                        <textarea
                          {...(romanEdit(line) ? { dir: 'ltr', lang: 'ur-Latn' } : textProps(target))}
                          className={`text-input dub-urdu ${romanEdit(line) ? '' : textProps(target).className}`}
                          rows={2}
                          value={edits[line.id] ?? baseText(line)}
                          disabled={busy}
                          title={romanEdit(line) ? 'Type in Roman Urdu. The voice gets it in Urdu script when you dub.' : undefined}
                          onChange={(e) => setEdits({ ...edits, [line.id]: e.target.value })}
                        />
                      )}
                      {!romanEdit(line) && line.subtitle_roman && (edits[line.id] ?? line.subtitle) === line.subtitle && (
                        <div className="dub-roman" title="How the subtitle is shown (Roman Urdu)">
                          {line.subtitle_roman}
                        </div>
                      )}
                      {line.check?.heard && !removedOf(line) && (
                        <div className="dub-heard" title="What the voice was heard saying, vowels included">
                          heard: {line.check.heard}
                        </div>
                      )}
                      <FitMeter
                        text={edits[line.id] ?? baseText(line)}
                        line={line}
                        timing={job.timing}
                        fitting={fitting.includes(line.id)}
                        disabled={busy || fitting.length > 0 || !!splitting?.saving}
                        onFit={() => handleFit([line.id])}
                        onUndo={line.id in fitUndo ? () => undoFit(line.id) : null}
                      />
                      <div className="dub-line-actions">
                        {!keepsOriginal(line) && (
                          <button
                            className="dub-fit-btn"
                            disabled={busy || !!splitting?.saving || !(edits[line.id] ?? baseText(line)).trim()}
                            onClick={() => handleDubLine(line.id)}
                            title="Generate only this line, then listen (about 3–5 minutes on this PC). The final video is built later with Generate."
                          >
                            {lineRun.includes(line.id) ? <RefreshCw size={12} className="spin-icon" /> : <Mic size={12} />}
                            {lineRun.includes(line.id)
                              ? LINE_STAGES[job.stage] || 'Working…'
                              : line.dub ? 'Dub this line again' : 'Dub this line'}
                          </button>
                        )}
                        <PlayButton
                          src={`/dub/jobs/${job.id}/lines/${line.id}/original.wav`}
                          label="Original"
                          playing={playing}
                          onPlay={playLine}
                          title="The actor's line, with the background"
                        />
                        {line.dub && !lineRun.includes(line.id) && (
                          <PlayButton
                            src={line.dub.url}
                            label={line.dub.rejected ? 'Dub (failed check)' : line.check?.kept_dub ? 'Dub (low match)' : 'Dub'}
                            playing={playing}
                            onPlay={playLine}
                            title={
                              line.dub.rejected
                                ? 'This take failed the check, so the final video keeps the original voice here. Reword the line and dub it again.'
                                : 'The dubbed line on its own, without background'
                            }
                          />
                        )}
                        <button
                          className={`dub-fit-btn dub-remove-btn ${removedOf(line) ? 'on' : ''}`}
                          disabled={busy || !!splitting?.saving}
                          title={removedOf(line)
                            ? 'Dub this line again: the actor speaks it in the dub'
                            : 'Leave this line out of the dub: the original video (voice and sound) plays here instead'}
                          onClick={() => {
                            const value = !removedOf(line);
                            const rest = { ...keepEdits };
                            if (value === !!line.keep) delete rest[line.id];
                            else rest[line.id] = value;
                            setKeepEdits(rest);
                          }}
                        >
                          {removedOf(line) ? 'Put back in dub' : 'Remove from dub'}
                        </button>
                        {line.id in keepEdits && (
                          <span className="dub-line-hint">
                            {keepEdits[line.id] ? 'removed' : 'put back'}: click Generate to update the video
                          </span>
                        )}
                        {(line.id in edits || line.id in tagEdits || line.id in accentEdits) && line.dub
                          && !lineRun.includes(line.id) && (
                          <span className="dub-line-hint">
                            {line.id in edits ? 'text' : line.id in tagEdits ? 'sound' : 'accent'} changed: dub again to hear it
                          </span>
                        )}
                      </div>
                    </div>
                  </div>
                ))}
              </div>

              <div className="form-group">
                <label className="form-label">
                  <span>Voice model</span>
                </label>
                <div className="input-tabs">
                  {voiceModels.includes('omnivoice') && (
                    <button
                      className={`tab-btn ${chosenModel === 'omnivoice' ? 'active' : ''}`}
                      onClick={() => setVoiceModel('omnivoice')}
                      disabled={busy}
                    >
                      OmniVoice — speaks your {T.name} exactly
                    </button>
                  )}
                  <button
                    className={`tab-btn ${chosenModel === 'xtts' ? 'active' : ''}`}
                    onClick={() => setVoiceModel('xtts')}
                    disabled={busy}
                  >
                    {target === 'ur' ? 'XTTS — via Hindi script' : 'XTTS — older model'}
                  </button>
                </div>
                <p className="dub-note">
                  {chosenModel === 'omnivoice'
                    ? `Reads the ${T.name} text in the boxes directly, so the voice says exactly your words.`
                    : target === 'ur'
                      ? 'Converts each line to Hindi script first, so some Hindi words may be spoken.'
                      : 'Faster, but cannot match the actor\'s timing as precisely.'}
                </p>
              </div>

              {target === 'en' && chosenModel === 'omnivoice' && (
                <div className="form-group">
                  <label className="form-label">
                    <span>English accent</span>
                  </label>
                  <div className="input-tabs dub-accents">
                    {ACCENTS.map(([value, label]) => (
                      <button
                        key={value}
                        className={`tab-btn ${accent === value ? 'active' : ''}`}
                        onClick={() => { setAccent(value); store.set('dub.accent3', value); }}
                        disabled={busy}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                  <p className="dub-note">
                    {accent === 'actor'
                      ? 'Cloned straight from the actor\'s Urdu clip: closest to his voice, but some words come out with his accent ("be-hind", "sacrifis"). A line that sounds wrong can pick British, American... in its Accent box.'
                      : `Correct English pronunciation in the actor's voice: each line is said once, then re-voiced from its own English take${accent === 'clear' ? '' : `, asking for a ${accentName(accent)} accent`}. About 3x slower per line. Each line can pick its own accent in its Accent box.`}
                    {accentUsed && accentUsed !== accent && ' Changing this redoes every line on the next Generate.'}
                  </p>
                </div>
              )}
              {target === 'en' && (
                <label className="dub-toggle">
                  <input
                    type="checkbox"
                    checked={wordEffects}
                    disabled={busy}
                    onChange={(e) => {
                      setWordEffects(e.target.checked);
                      store.set('dub.wordEffects', e.target.checked ? 'on' : 'off');
                    }}
                  />
                  <span>
                    Word effects: stretch <b>~words~</b> and stress <b>*words*</b> like the actor (switch off and
                    Generate again to compare)
                  </span>
                </label>
              )}
              {chosenModel === 'omnivoice' && (
                <label className="dub-toggle">
                  <input
                    type="checkbox"
                    checked={turns}
                    disabled={busy}
                    onChange={(e) => {
                      setTurns(e.target.checked);
                      store.set('dub.turns', e.target.checked ? 'on' : 'off');
                    }}
                  />
                  <span>
                    <b>One take per speaker turn</b>: back-to-back lines of one person, and the parts of a line
                    (" | "), are spoken in one go and cut at the pauses, so the voice carries a sentence through
                    instead of dropping at every cut. Without speakers found, only lines that go on with one sentence
                    are joined. Switch off and Generate again to compare with line by line.
                  </span>
                </label>
              )}
              <button className="generate-btn" disabled={busy || !!splitting?.saving} onClick={handleGenerate}>
                {job.state === 'generating' ? (
                  <>
                    <div className="spinner"></div>
                    <span>{lineRun.length ? `Dubbing line… (${LINE_STAGES[job.stage] || 'working'})` : 'Generating dubbed voice…'}</span>
                  </>
                ) : job.needs_mix && !hasEdits && !switchingModel ? (
                  <>
                    <Sparkles size={18} />
                    <span>Build the final {job.audio_only ? 'audio' : 'video'} with your dubbed lines</span>
                  </>
                ) : (
                  <>
                    <Sparkles size={18} />
                    <span>
                      {job.generated && !switchingModel
                        ? `Regenerate ${hasEdits ? 'edited' : 'rejected'} lines`
                        : `Generate ${T.name} Dubbed Voice`}
                    </span>
                  </>
                )}
              </button>

              {job.state === 'generating' && !lineRun.length && (
                <>
                  <StepList steps={GENERATE_STEPS} status={job} active phase="generate" />
                  {job.progress && job.progress.total > 0 && (
                    <p className="dub-note">
                      Line {Math.min(job.progress.done + 1, job.progress.total)} of {job.progress.total} — about{' '}
                      {SECONDS_PER_LINE[job.voice_model] || 30} s per line on CPU
                    </p>
                  )}
                  {job.stage === 'queued' && <p className="dub-note">{STAGE_LABELS.queued}</p>}
                </>
              )}
            </>
          )}
        </div>

        {/* Step 3: Result */}
        {(files.dubbed_video || (job?.audio_only && files.dubbed_mp3)) && job.state !== 'generating' && (
          <div className="card result-card">
            <div className="card-header">
              <span className="step-tag" style={{ color: '#34d399' }}>
                <CheckCircle2 size={16} /> Result Ready
              </span>
              <span className="card-title">{T.name} Dubbed {files.dubbed_video ? 'Video' : 'Audio'}</span>
            </div>

            {files.dubbed_video ? (
              <video className="dub-video" controls src={files.dubbed_video + v} key={`dub${v}`}>
                <track kind="subtitles" srcLang={target} label={T.native} src={`/dub/jobs/${job.id}/subtitles.vtt${v}`} default />
              </video>
            ) : (
              <div className="audio-player-wrapper">
                <audio controls src={files.dubbed_mp3 + v} key={`dub${v}`} />
              </div>
            )}

            {rejected > 0 && (
              <p className="dub-note">
                {rejected} line{rejected > 1 ? 's' : ''} came out unclear and kept the original {S.name} voice. Shorten or
                reword {rejected > 1 ? 'them' : 'it'} above and click Regenerate.
              </p>
            )}

            <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap' }}>
              {files.dubbed_video && (
                <a href={files.dubbed_video} download className="download-link">
                  <Download size={14} /> Video (MP4)
                </a>
              )}
              {files.dubbed_ogg && (
                <a href={files.dubbed_ogg} download className="download-link">
                  <Download size={14} /> WhatsApp voice note (OGG)
                </a>
              )}
              {files.dubbed_mp3 && (
                <a href={files.dubbed_mp3} download className="download-link">
                  <Download size={14} /> Dubbed audio (MP3)
                </a>
              )}
              {files.subtitles_srt && (
                <a href={files.subtitles_srt} download className="download-link">
                  <Download size={14} /> Subtitles (SRT)
                </a>
              )}
            </div>
          </div>
        )}
      </div>
    </>
  );
}
