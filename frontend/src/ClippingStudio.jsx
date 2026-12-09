import React, { useEffect, useRef, useState } from 'react';
import {
  Upload,
  Film,
  Scissors,
  Sparkles,
  Download,
  CheckCircle2,
  AlertCircle,
  RefreshCw,
  Circle,
  Languages,
  Type,
  Wand2,
  ExternalLink,
} from 'lucide-react';

// Clipping: upload a 5-20 minute video, the AI picks the best short clips, then dub one and/or
// burn in styled subtitles. Runs on the dubbing server (/dub/clips/...).

const store = {
  get: (k) => {
    try {
      return localStorage.getItem(k);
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

const LAST_KEY = 'clip.lastJob';
const LANGS = [
  { id: 'ur', label: 'Urdu' },
  { id: 'en', label: 'English' },
];
const PROVIDERS = [
  { id: 'openai', label: 'ChatGPT' },
  { id: 'gemini', label: 'Gemini' },
];
const LENGTHS = [
  { id: 'short', label: 'Short', hint: '15–35 s' },
  { id: 'medium', label: 'Medium', hint: '30–60 s' },
  { id: 'long', label: 'Long', hint: '45–90 s' },
];
const STYLES = [
  { id: 'highlight', label: 'Highlight', hint: 'Spoken word lights up' },
  { id: 'bold', label: 'Bold pop', hint: '1–2 big words at a time' },
  { id: 'karaoke', label: 'Karaoke', hint: 'Words fill in as spoken' },
  { id: 'box', label: 'Clean box', hint: 'Calm, on a dark box' },
];
const SHAPES = [
  { id: 'original', label: 'Original' },
  { id: 'vertical', label: 'Vertical 9:16' },
  { id: 'face', label: 'Vertical, follow face' },
  { id: 'square', label: 'Square 1:1' },
];
const SIZES = [
  { id: 'small', label: 'Small' },
  { id: 'medium', label: 'Medium' },
  { id: 'large', label: 'Large' },
];
const POSITIONS = [
  { id: 'bottom', label: 'Bottom' },
  { id: 'middle', label: 'Middle' },
  { id: 'top', label: 'Top' },
];
const STEPS = [
  ['analyze', 'Extracting the audio and transcribing with Whisper'],
  ['suggest', 'Asking the AI for the best clips'],
  ['cut', 'Cutting the clips'],
];
const DUB_STAGES = {
  queued: 'Waiting for the previous job to finish…',
  prepare: 'Separating the voices from the music…',
  transcribe: 'Transcribing…',
  diarize: 'Finding who speaks…',
  translate: 'Writing the subtitles…',
  synth: 'Generating the dubbed voices…',
  check: 'Checking each line…',
  mix: 'Building the dubbed clip…',
};

const fmt = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;

function Tabs({ options, value, onChange, disabled, className = '' }) {
  return (
    <div className={`input-tabs ${className}`}>
      {options.map((o) => (
        <button
          key={o.id}
          className={`tab-btn ${value === o.id ? 'active' : ''}`}
          onClick={() => onChange(o.id)}
          disabled={disabled || o.disabled}
          title={o.title}
        >
          {o.label}
          {o.hint && <span className="clip-tab-hint">{o.hint}</span>}
        </button>
      ))}
    </div>
  );
}

function StylePreview({ id }) {
  if (id === 'karaoke') {
    return (
      <span className="clip-sample karaoke">
        <b>these mountains</b> hold beauty
      </span>
    );
  }
  if (id === 'box') {
    return (
      <span className="clip-sample box">
        <span className="clip-box">
          these <b>mountains</b> hold beauty
        </span>
      </span>
    );
  }
  if (id === 'bold') {
    return <span className="clip-sample bold">MOUNTAINS</span>;
  }
  return (
    <span className="clip-sample highlight">
      THESE <b>MOUNTAINS</b> HOLD
    </span>
  );
}

export default function ClippingStudio({ onOpenDub }) {
  const [job, setJob] = useState(null);
  const [pastJobs, setPastJobs] = useState([]);
  const [uploading, setUploading] = useState(false);
  const [errorMsg, setErrorMsg] = useState(null);
  const [language, setLanguage] = useState(() => store.get('clip.language') || 'ur');
  const [provider, setProvider] = useState(() => store.get('clip.provider2') || 'openai');
  const [length, setLength] = useState(() => store.get('clip.length') || 'medium');
  const [count, setCount] = useState(() => Number(store.get('clip.count')) || 4);
  const [instruction, setInstruction] = useState('');
  // Gaming streams: clips built around the streamer; game voices are not captioned or dubbed.
  const [streamerOnly, setStreamerOnly] = useState(() => store.get('clip.streamerOnly') === 'on');
  const [link, setLink] = useState(''); // a YouTube (or other) video link instead of a file
  const [partFrom, setPartFrom] = useState(''); // only this part of a long video or finished stream
  const [partTo, setPartTo] = useState('');
  const [sent, setSent] = useState(null); // upload progress of a big video, 0-1
  const [selected, setSelected] = useState(null);
  const [voice, setVoice] = useState('original'); // 'original' | 'dub'
  const [look, setLook] = useState(() => {
    try {
      return { style: 'highlight', shape: 'vertical', size: 'medium', position: 'bottom', ...JSON.parse(store.get('clip.look') || '{}') };
    } catch {
      return { style: 'highlight', shape: 'vertical', size: 'medium', position: 'bottom' };
    }
  });
  const [busyAction, setBusyAction] = useState(null);
  const pollRef = useRef(null);

  const setLookValue = (key, value) => {
    const next = { ...look, [key]: value };
    setLook(next);
    store.set('clip.look', JSON.stringify(next));
  };

  const call = async (url, options, what) => {
    setErrorMsg(null);
    const res = await fetch(url, options);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Could not ${what}.`);
    return data;
  };

  const openJob = (id) => {
    if (!id) return;
    fetch(`/dub/clips/${id}`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!data) return;
        setJob(data);
        setSelected(Number(store.get(`clip.selected.${id}`)) || null);   // the clip chosen last time
        setErrorMsg(null);
        store.set(LAST_KEY, id);
      })
      .catch(() => {});
  };

  useEffect(() => {
    openJob(store.get(LAST_KEY));
  }, []);

  useEffect(() => {
    fetch('/dub/clips')
      .then((res) => (res.ok ? res.json() : []))
      .then((data) => setPastJobs(Array.isArray(data) ? data : []))
      .catch(() => {});
  }, [job?.id, job?.state]);

  const clips = job?.clips || [];
  const clip = clips.find((c) => c.n === selected) || null;
  const working = job && job.state === 'processing';
  const dubWorking = clips.some((c) => c.dub && ['processing', 'generating'].includes(c.dub.state));
  const renderWorking = clips.some((c) => Object.values(c.renders || {}).some((r) => ['queued', 'working'].includes(r.state)));
  const xdubWorking = clips.some((c) => Object.values(c.xdubs || {}).some((x) => ['queued', 'working'].includes(x.state)));

  // Poll while anything is being worked on (the clips, a clip's dub or a render).
  useEffect(() => {
    clearInterval(pollRef.current);
    if (!job || !(working || dubWorking || renderWorking || xdubWorking)) return undefined;
    pollRef.current = setInterval(() => {
      fetch(`/dub/clips/${job.id}`)
        .then((res) => (res.ok ? res.json() : null))
        .then((data) => data && setJob(data))
        .catch(() => {});
    }, 3000);
    return () => clearInterval(pollRef.current);
  }, [job?.id, working, dubWorking, renderWorking, xdubWorking]);

  useEffect(() => {
    if (clip?.dub?.state === 'done' && voice === 'original' && !clip.renders?.original) setVoice('dub');
  }, [clip?.dub?.state]);

  const PIECE = 40 * 1024 * 1024;
  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    const form = new FormData();
    if (file.size <= PIECE) {
      form.append('video', file);
      startJob(form);
      return;
    }
    // A big video: sent in 40 MB pieces, then joined on the server.
    setUploading(true);
    setErrorMsg(null);
    const id = Array.from(crypto.getRandomValues(new Uint8Array(12)), (b) => b.toString(16).padStart(2, '0')).join('');
    const pieces = Math.ceil(file.size / PIECE);
    try {
      for (let i = 0; i < pieces; i += 1) {
        const part = new FormData();
        part.append('index', String(i));
        part.append('chunk', file.slice(i * PIECE, (i + 1) * PIECE), `${i}.part`);
        let tries = 0;
        for (;;) {
          try {
            // eslint-disable-next-line no-await-in-loop
            await call(`/dub/clips/upload/${id}`, { method: 'POST', body: part }, 'upload the video');
            break;
          } catch (err) {
            tries += 1;
            if (tries >= 3) throw err;                // a dropped connection: try that piece again
          }
        }
        setSent((i + 1) / pieces);
      }
    } catch (err) {
      setErrorMsg(err.message);
      setUploading(false);
      setSent(null);
      return;
    }
    setSent(null);
    form.append('upload_id', id);
    form.append('filename', file.name);
    startJob(form);
  };

  // A link: the server downloads the video, then carries on as with an upload.
  const handleLink = (record = 0) => {
    if (!link.trim()) return;
    const form = new FormData();
    form.append('link', link.trim());
    if (record) form.append('record', String(record));
    else {
      if (partFrom.trim()) form.append('start', partFrom.trim());
      if (partTo.trim()) form.append('end', partTo.trim());
    }
    startJob(form);
  };

  const startJob = async (form) => {
    setUploading(true);
    setJob(null);
    setSelected(null);
    form.append('language', language);
    form.append('provider', provider);
    form.append('length', length);
    form.append('count', String(count));
    form.append('instruction', instruction);
    form.append('streamer_only', streamerOnly ? 'true' : 'false');
    try {
      const data = await call('/dub/clips', { method: 'POST', body: form }, 'upload the video');
      setJob(data);
      store.set(LAST_KEY, data.id);
      if (form.has('link')) {
        setLink('');
        setPartFrom('');
        setPartTo('');
      }
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setUploading(false);
    }
  };

  const askAgain = async () => {
    try {
      const data = await call(
        `/dub/clips/${job.id}/suggest`,
        { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ provider, length, count, instruction, streamer_only: streamerOnly }) },
        'ask the AI again',
      );
      setSelected(null);
      setJob(data);
    } catch (err) {
      setErrorMsg(err.message);
    }
  };

  const dubClip = async () => {
    const direction = job.language === 'ur' ? 'ur-en' : 'en-ur';
    setBusyAction('dub');
    try {
      const data = await call(
        `/dub/clips/${job.id}/clips/${clip.n}/dub`,
        { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ direction }) },
        'start dubbing this clip',
      );
      setJob(data);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusyAction(null);
    }
  };

  const generateDub = async () => {
    setBusyAction('generate');
    try {
      await call(
        `/dub/jobs/${clip.dub.id}/generate`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ accent: store.get('dub.accent3') || 'actor' }),
        },
        'generate the dub',
      );
      const data = await call(`/dub/clips/${job.id}`, {}, 'refresh');
      setJob(data);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusyAction(null);
    }
  };

  const quickDub = async (lang) => {
    setBusyAction('xdub');
    try {
      const data = await call(
        `/dub/clips/${job.id}/clips/${clip.n}/xdub`,
        { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ lang, provider }) },
        'start the dub',
      );
      setJob(data);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusyAction(null);
    }
  };

  const render = async () => {
    setBusyAction('render');
    try {
      const data = await call(
        `/dub/clips/${job.id}/clips/${clip.n}/render`,
        { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ audio: voice, ...look }) },
        'render the clip',
      );
      setJob(data);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusyAction(null);
    }
  };

  const target = job?.language === 'ur' ? 'English' : 'Urdu';
  const dub = clip?.dub;
  const dubReady = dub?.state === 'done' && !!dub.video;
  const xlang = voice.startsWith('x') ? voice.slice(1) : null;
  const xname = xlang ? job?.languages?.[xlang] || xlang : null;
  const xd = xlang ? clip?.xdubs?.[xlang] : null;
  const xReady = xd?.state === 'done' && !!xd.video;
  const audioReady = voice === 'original' || (voice === 'dub' ? dubReady : xReady);
  const voiceLabel = voice === 'dub' ? `${target} dub` : xlang ? `${xname} dub` : 'original voice';
  const rendering = clip && ['queued', 'working'].includes(clip.renders?.[voice]?.state);
  const result = clip?.renders?.[voice];
  const first = job?.record
    ? ['record', `Recording ${job.record} minutes of the live stream`]
    : ['download', job?.part ? 'Downloading the video, then cutting out your part' : 'Downloading the video from the link'];
  const clipSteps = job?.streamer_only
    ? [STEPS[0], ['voices', "Finding the streamer's voice (speaker detection)"], ...STEPS.slice(1)]
    : STEPS;
  const steps = job?.link ? [first, ...clipSteps] : clipSteps;
  const currentStep = steps.findIndex(([s]) => s === job?.stage);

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
              Upload a Long Video
            </span>
          </div>
          <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
            Upload a 5–20 minute video. Whisper writes down everything that is said, then the AI picks the moments
            that work best as short clips (Shorts, Reels, TikTok).
          </p>

          {pastJobs.length > 0 && (
            <div className="form-group">
              <label className="form-label">
                <span>Previous videos</span>
              </label>
              <select
                className="dub-speaker dub-past-jobs"
                value={pastJobs.some((x) => x.id === job?.id) ? job.id : ''}
                disabled={uploading}
                onChange={(e) => openJob(e.target.value)}
              >
                <option value="">Open a previous video…</option>
                {pastJobs.map((x) => (
                  <option key={x.id} value={x.id}>
                    {`${x.filename} · ${
                      x.state === 'ready' ? `${x.clips} clip${x.clips === 1 ? '' : 's'}` : x.state === 'error' ? 'stopped with an error' : 'working…'
                    }${x.created ? ` · ${new Date(x.created * 1000).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })}` : ''}`}
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="form-group">
            <label className="form-label">
              <span>Spoken language</span>
            </label>
            <Tabs
              options={LANGS}
              value={language}
              disabled={uploading || working}
              onChange={(v) => {
                setLanguage(v);
                store.set('clip.language', v);
              }}
            />
          </div>

          <div className="form-group">
            <label className="form-label">
              <span>AI that picks the clips</span>
            </label>
            <Tabs
              options={PROVIDERS.map((p) => ({
                ...p,
                disabled: job?.providers && !job.providers[p.id],
                title: job?.providers && !job.providers[p.id] ? 'No API key for this AI in .env' : undefined,
              }))}
              value={provider}
              disabled={uploading || working}
              onChange={(v) => {
                setProvider(v);
                store.set('clip.provider2', v);
              }}
            />
          </div>

          <div className="form-group">
            <label className="form-label">
              <span>Clip length</span>
            </label>
            <Tabs
              options={LENGTHS}
              value={length}
              disabled={uploading || working}
              onChange={(v) => {
                setLength(v);
                store.set('clip.length', v);
              }}
            />
          </div>

          <div className="form-group">
            <label className="form-label">
              <span>How many clips</span>
            </label>
            <Tabs
              options={[3, 4, 5].map((n) => ({ id: n, label: String(n) }))}
              value={count}
              disabled={uploading || working}
              onChange={(v) => {
                setCount(v);
                store.set('clip.count', String(v));
              }}
            />
          </div>

          <div className="form-group">
            <label className="form-label">
              <span>What to look for (optional)</span>
            </label>
            <textarea
              className="text-input"
              rows={2}
              placeholder="e.g. funny moments, emotional scenes, travel tips…"
              value={instruction}
              disabled={uploading || working}
              onChange={(e) => setInstruction(e.target.value)}
            />
          </div>

          <label className="dub-toggle">
            <input
              type="checkbox"
              checked={streamerOnly}
              disabled={uploading || working}
              onChange={(e) => {
                setStreamerOnly(e.target.checked);
                store.set('clip.streamerOnly', e.target.checked ? 'on' : 'off');
              }}
            />
            <span>
              <b>Streamer only</b> (gaming): clips are built around the streamer; game characters and other voices are
              not captioned or dubbed (their original sound plays). Needs speaker detection (HF_TOKEN). To use it on a
              video already here, tick it and click Ask again.
            </span>
          </label>

          <div className="recorder-box" style={{ cursor: uploading || working ? 'not-allowed' : 'pointer' }}>
            <input
              type="file"
              accept="video/*"
              id="clip-upload"
              style={{ display: 'none' }}
              onChange={handleUpload}
              disabled={uploading || working}
            />
            <label
              htmlFor="clip-upload"
              style={{ cursor: 'inherit', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '0.75rem' }}
            >
              <div className="mic-circle-btn" style={{ width: '56px', height: '56px' }}>
                {uploading ? <div className="spinner"></div> : <Upload size={22} />}
              </div>
              <div>
                <p style={{ fontWeight: 600 }}>
                  {uploading ? (sent != null ? `Uploading… ${Math.round(sent * 100)}%` : 'Uploading…') : job ? job.filename : 'Choose a video'}
                </p>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                  {job ? `${job.duration ? `${fmt(job.duration)} min` : 'downloading…'} • click to upload a different video` : 'MP4, MKV, MOV or WebM, 1 minute to 3 hours'}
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
              disabled={uploading || working}
              onChange={(e) => setLink(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && handleLink()}
            />
            <button className="dub-fit-btn" onClick={() => handleLink()} disabled={uploading || working || !link.trim()}>
              <Download size={12} /> Get video
            </button>
          </div>
          {link.trim() && (
            <div className="link-options">
              <div className="link-part">
                <span>Only part of it (optional):</span>
                <input
                  className="text-input link-time"
                  placeholder="from 1:05:00"
                  value={partFrom}
                  disabled={uploading || working}
                  onChange={(e) => setPartFrom(e.target.value)}
                />
                <input
                  className="text-input link-time"
                  placeholder="to 1:20:00"
                  value={partTo}
                  disabled={uploading || working}
                  onChange={(e) => setPartTo(e.target.value)}
                />
              </div>
              <div className="link-part">
                <span>Live stream now: record the next</span>
                {[15, 30, 60].map((m) => (
                  <button key={m} className="dub-fit-btn" onClick={() => handleLink(m)} disabled={uploading || working}>
                    {m} min
                  </button>
                ))}
              </div>
              <p className="dub-note">
                From / To takes just that part of a long video or a finished stream (up to 3 hours). A stream that is
                still live is recorded from now on; going back in a live stream is not possible.
              </p>
            </div>
          )}
          <p className="dub-note">Use only videos you own or have permission to use. YouTube sometimes blocks downloads on Colab; then upload the file.</p>

          {job?.input_url && (
            <a className="download-link clip-full" href={job.input_url} download>
              <Download size={14} />{' '}
              {job.record ? 'Download the full live recording' : job.part ? 'Download this part of the video' : 'Download the full video'}
            </a>
          )}
          {job?.recording && (
            <p className="dub-note">
              The live recording is also kept in the <b>recordings</b> folder next to your jobs (on Colab: Drive,
              VocalMorph/work/recordings).
            </p>
          )}

          {working && (
            <div className="dub-steps">
              {steps.map(([step, label], i) => {
                const running = currentStep === i;
                const done = currentStep > i;
                return (
                  <div key={step} className={`dub-step ${done ? 'done' : ''} ${running ? 'running' : ''}`}>
                    {running ? <RefreshCw size={15} className="spin-icon" /> : done ? <CheckCircle2 size={15} /> : <Circle size={15} />}
                    <span>
                      {label}
                      {running && ['analyze', 'voices', 'record'].includes(step) && job.progress != null && ` (${Math.round(job.progress * 100)}%)`}
                    </span>
                  </div>
                );
              })}
              {job.stage === 'queued' && <p className="dub-note">Waiting for the previous job to finish…</p>}
            </div>
          )}

          {job && ['ready', 'error'].includes(job.state) && (
            <button
              className="dub-fit-btn"
              style={{ alignSelf: 'flex-start' }}
              onClick={askAgain}
              title="Pick clips again with the settings above (no new transcription)"
            >
              <RefreshCw size={12} /> Ask {PROVIDERS.find((p) => p.id === provider)?.label} again
            </button>
          )}
        </div>

        {/* Step 2: The clips */}
        <div className="card">
          <div className="card-header">
            <span className="step-tag">Step 2</span>
            <span className="card-title">
              <Scissors size={18} color="#818cf8" />
              Suggested Clips
            </span>
          </div>
          {!clips.length ? (
            <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
              {working ? 'The clips appear here when the AI has picked them.' : 'Upload a video to get clip suggestions.'}
            </p>
          ) : (
            <>
              <p className="dub-note">
                Picked by {job.provider_used === 'openai' ? 'ChatGPT' : 'Gemini'}. Watch them, then choose one to dub and add subtitles.
              </p>
              {job.streamer?.error && <p className="dub-note">Streamer only is off for this video: {job.streamer.error}</p>}
              {job.streamer && !job.streamer.error && job.streamer.lines != null && (
                <p className="dub-note">
                  Streamer only: {job.streamer.voices} voice{job.streamer.voices === 1 ? '' : 's'} heard; the streamer
                  talks {Math.round(job.streamer.share * 100)}% of the time. {job.streamer.game_lines} of{' '}
                  {job.streamer.lines} sentences are game or other voices: not captioned or dubbed.
                </p>
              )}
              <div className="clip-list">
                {clips.map((c) => (
                  <div key={c.n} className={`clip-card ${selected === c.n ? 'selected' : ''}`}>
                    {c.preview && <video className="clip-video" controls preload="none" poster={c.thumb || undefined} src={c.preview} />}
                    <div className="clip-info">
                      <div className="clip-title-row">
                        <span className="clip-title">{c.title || `Clip ${c.n}`}</span>
                        <span className="clip-score" title="How likely this is to do well as a short (AI's guess)">
                          {c.score}/10
                        </span>
                      </div>
                      <span className="clip-time">
                        {fmt(c.start)}–{fmt(c.end)} · {Math.round(c.end - c.start)} s
                      </span>
                      {c.hook && <p className="clip-text"><b>Hook:</b> {c.hook}</p>}
                      {c.reason && <p className="clip-text"><b>Why:</b> {c.reason}</p>}
                      <details className="clip-text">
                        <summary>What is said</summary>
                        <span dir="auto">{c.text}</span>
                      </details>
                      <button
                        className={`dub-fit-btn ${selected === c.n ? 'dub-remove-btn on' : ''}`}
                        onClick={() => {
                          const next = selected === c.n ? null : c.n;
                          setSelected(next);
                          store.set(`clip.selected.${job.id}`, next ? String(next) : '');
                        }}
                      >
                        {selected === c.n ? <CheckCircle2 size={12} /> : <Wand2 size={12} />}
                        {selected === c.n ? 'Selected' : 'Use this clip'}
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      </div>

      {/* Step 3: Dub and subtitles for the chosen clip */}
      {clip && (
        <div className="card" style={{ marginTop: '1.75rem' }}>
          <div className="card-header">
            <span className="step-tag">Step 3</span>
            <span className="card-title">
              <Sparkles size={18} color="#818cf8" />
              Clip {clip.n}: {clip.title}
            </span>
          </div>

          <div className="studio-grid">
            <div>
              <div className="form-group">
                <label className="form-label">
                  <span>
                    <Languages size={15} color="#818cf8" /> Language
                  </span>
                </label>
                <select className="dub-speaker dub-past-jobs" value={voice} onChange={(e) => setVoice(e.target.value)}>
                  <option value="original">Original voice ({job.language === 'ur' ? 'Urdu' : 'English'})</option>
                  <option value="dub">Dub to {target}, with line review</option>
                  <optgroup label="Quick dub into another language">
                    {Object.entries(job.languages || {})
                      .filter(([code]) => code !== job.language)
                      .map(([code, name]) => (
                        <option key={code} value={`x${code}`}>
                          {name}
                          {clip.xdubs?.[code]?.state === 'done' ? ' ✓' : ''}
                        </option>
                      ))}
                  </optgroup>
                </select>
                <p className="dub-note">
                  {xlang
                    ? `Quick dub: ${PROVIDERS.find((p) => p.id === provider)?.label} translates each sentence into ${xname}, sized to the time the speaker took, and OmniVoice says it in that speaker's own cloned voice. No line review; their accent may carry over a little.`
                    : voice === 'dub'
                      ? 'The full dub, in the speakers\' own cloned voices: every line can be reviewed in Video Dubbing.'
                      : 'The clip as it is, with styled subtitles.'}
                </p>
              </div>

              {xlang && (
                <div className="form-group clip-dub-box">
                  {(!xd || xd.state === 'error') && (
                    <button className="generate-btn" onClick={() => quickDub(xlang)} disabled={busyAction === 'xdub'}>
                      {busyAction === 'xdub' ? <RefreshCw size={16} className="spin-icon" /> : <Languages size={16} />}
                      {xd?.state === 'error' ? `Try the ${xname} dub again` : `Dub this clip to ${xname}`}
                    </button>
                  )}
                  {xd?.state === 'error' && <p className="dub-note">That did not work: {xd.error}</p>}
                  {xd && ['queued', 'working'].includes(xd.state) && (
                    <div className="dub-step running">
                      <RefreshCw size={15} className="spin-icon" />
                      <span>
                        {xd.state === 'queued'
                          ? 'Waiting for the previous job to finish…'
                          : `Dubbing into ${xname}: translating, separating the voice, then speaking each line (a few minutes)…`}
                      </span>
                    </div>
                  )}
                  {xReady && (
                    <>
                      <label className="form-label">
                        <span>
                          <CheckCircle2 size={15} color="#34d399" /> {xname} dub
                        </span>
                        <span className="clip-actions">
                          <a href={xd.video} download className="download-link">
                            <Download size={14} /> MP4
                          </a>
                          {xd.srt && (
                            <a href={xd.srt} download className="download-link">
                              <Download size={14} /> .SRT
                            </a>
                          )}
                        </span>
                      </label>
                      <video className="dub-video" controls src={xd.video} key={xd.video} />
                      <button className="dub-fit-btn" onClick={() => quickDub(xlang)} disabled={busyAction === 'xdub'}>
                        <RefreshCw size={12} /> Dub again (new translation and voices)
                      </button>
                    </>
                  )}
                </div>
              )}

              {voice === 'dub' && (
                <div className="form-group clip-dub-box">
                  {!dub && (
                    <>
                      <p className="dub-note">
                        The clip goes to Video Dubbing as a normal job: its lines are transcribed and translated first, then you
                        can review them (accent, Remove from dub…) or dub straight away.
                      </p>
                      <button className="generate-btn" onClick={dubClip} disabled={busyAction === 'dub'}>
                        {busyAction === 'dub' ? <RefreshCw size={16} className="spin-icon" /> : <Languages size={16} />}
                        Dub this clip to {target}
                      </button>
                    </>
                  )}
                  {dub && dub.state === 'missing' && (
                    <p className="dub-note">The dubbing job for this clip was deleted. Choose another clip or upload again.</p>
                  )}
                  {dub && ['processing', 'generating'].includes(dub.state) && (
                    <div className="dub-step running">
                      <RefreshCw size={15} className="spin-icon" />
                      <span>
                        {dub.state === 'processing' ? 'Preparing the dub: ' : 'Dubbing: '}
                        {DUB_STAGES[dub.stage] || 'Working…'}
                      </span>
                    </div>
                  )}
                  {dub && dub.state === 'error' && <p className="dub-note">The dub stopped: {dub.error}</p>}
                  {dub && ['ready', 'error', 'done'].includes(dub.state) && (
                    <div className="clip-actions">
                      {dub.state !== 'done' && (
                        <button className="generate-btn" onClick={generateDub} disabled={busyAction === 'generate'}>
                          {busyAction === 'generate' ? <RefreshCw size={16} className="spin-icon" /> : <Sparkles size={16} />}
                          {dub.generated ? 'Continue the dub' : 'Dub it now'}
                        </button>
                      )}
                      <button className="dub-fit-btn" onClick={() => onOpenDub(dub.id)}>
                        <ExternalLink size={12} /> {dub.state === 'done' ? 'Fix lines in Video Dubbing' : 'Review lines first in Video Dubbing'}
                      </button>
                    </div>
                  )}
                  {dubReady && (
                    <>
                      <p className="dub-note">The dub is ready. Add styled subtitles below, or fix lines in Video Dubbing.</p>
                      <video className="dub-video" controls src={dub.video} />
                    </>
                  )}
                </div>
              )}
            </div>

            <div>
              <div className="form-group">
                <label className="form-label">
                  <span>
                    <Type size={15} color="#818cf8" /> Subtitle style
                  </span>
                </label>
                <div className="clip-styles">
                  {STYLES.map((s) => (
                    <button
                      key={s.id}
                      className={`clip-style ${look.style === s.id ? 'active' : ''}`}
                      onClick={() => setLookValue('style', s.id)}
                    >
                      <StylePreview id={s.id} />
                      <span className="clip-style-name">{s.label}</span>
                      <span className="clip-tab-hint">{s.hint}</span>
                    </button>
                  ))}
                </div>
              </div>
              <div className="form-group">
                <label className="form-label">
                  <span>Shape</span>
                </label>
                <Tabs options={SHAPES} value={look.shape} onChange={(v) => setLookValue('shape', v)} />
                {['vertical', 'square'].includes(look.shape) && <p className="dub-note">Cropped from the middle of the picture.</p>}
                {look.shape === 'face' && (
                  <p className="dub-note">
                    9:16 that follows the main face: holds still while it stays in the middle, glides when it moves,
                    jumps at a cut. Shots without a face stay where they were.
                  </p>
                )}
              </div>
              <div className="form-group">
                <label className="form-label">
                  <span>Text size</span>
                </label>
                <Tabs options={SIZES} value={look.size} onChange={(v) => setLookValue('size', v)} />
              </div>
              <div className="form-group">
                <label className="form-label">
                  <span>Position</span>
                </label>
                <Tabs options={POSITIONS} value={look.position} onChange={(v) => setLookValue('position', v)} />
              </div>

              <button
                className="generate-btn"
                onClick={render}
                disabled={busyAction === 'render' || rendering || !audioReady}
                title={!audioReady ? 'Dub this clip first' : undefined}
              >
                {rendering ? <RefreshCw size={16} className="spin-icon" /> : <Sparkles size={16} />}
                {rendering
                  ? result?.state === 'queued'
                    ? 'Waiting for the previous job…'
                    : 'Adding subtitles…'
                  : `Make the clip with subtitles (${voiceLabel})`}
              </button>
              {!audioReady && <p className="dub-note">Dub this clip first (on the left).</p>}
              {result?.state === 'error' && <p className="dub-note">That did not work: {result.error}</p>}
              {result?.url && (
                <div className="form-group" style={{ marginTop: '1rem' }}>
                  <label className="form-label">
                    <span>
                      <CheckCircle2 size={15} color="#34d399" /> Your clip
                    </span>
                    <a href={result.url} download className="download-link">
                      <Download size={14} /> MP4
                    </a>
                  </label>
                  <video className="dub-video clip-result" controls src={result.url} key={result.url} />
                  {result.options && (
                    <p className="dub-note">
                      Made with {STYLES.find((s) => s.id === result.options.style)?.label},{' '}
                      {SHAPES.find((s) => s.id === result.options.shape)?.label.toLowerCase()}. Change the settings and click the
                      button again to make it differently.
                    </p>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
