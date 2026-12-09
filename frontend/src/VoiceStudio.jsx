import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle, CheckCircle2, Download, Mic, Pencil, Sparkles, Square, Trash2, Upload, UserRound,
} from 'lucide-react';
import { WavAudioRecorder } from './utils/audioRecorder';

// Voice Studio: save a voice once, then make it say any text (OmniVoice, server on port 9002).

const SERVER_HINT = 'Is the Voice Studio server running? Restart start_studio.bat (it opens a "VocalMorph Voice Studio" window).';

async function api(path, options) {
  let res;
  try {
    res = await fetch(path, options);
  } catch {
    throw new Error(SERVER_HINT);
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || (res.status >= 500 ? SERVER_HINT : `Request failed (${res.status})`));
  return data;
}

// Polls a job until it is done; onStep gets the progress text.
async function waitForJob(jobId, onStep) {
  for (;;) {
    const job = await api(`/voice/jobs/${jobId}`);
    onStep(job.state === 'queued' && job.queue_position > 0
      ? `Waiting for ${job.queue_position} other task${job.queue_position > 1 ? 's' : ''}…`
      : job.step, job);
    if (job.state === 'done') return job.result;
    if (job.state === 'error') throw new Error(job.error);
    await new Promise((r) => setTimeout(r, 1500));
  }
}

function load(key, fallback) {
  try {
    return localStorage.getItem(key) ?? fallback;
  } catch {
    return fallback;
  }
}

function save(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* storage blocked: fine */
  }
}

export default function VoiceStudio() {
  const [voices, setVoices] = useState([]);
  const [voiceId, setVoiceId] = useState(() => load('voice.selected', ''));
  const [errorMsg, setErrorMsg] = useState(null);

  // New voice
  const [newName, setNewName] = useState('');
  const [sampleLang, setSampleLang] = useState(() => load('voice.sampleLang', 'ur'));
  const [clean, setClean] = useState(false);
  const [adding, setAdding] = useState(null); // progress text while a voice is being prepared
  const [recording, setRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const recorder = useRef(null);
  const timer = useRef(null);

  // Editing the selected voice
  const [editing, setEditing] = useState(false);
  const [editName, setEditName] = useState('');
  const [editText, setEditText] = useState('');
  const [saving, setSaving] = useState(null);

  // Speaking
  const [text, setText] = useState(() => load('voice.text', ''));
  const [lang, setLang] = useState(() => load('voice.lang', 'en'));
  const [speed, setSpeed] = useState(1.0);
  const [takes, setTakes] = useState(1);
  const [speaking, setSpeaking] = useState(null);
  const [elapsed, setElapsed] = useState(0);
  const [results, setResults] = useState(null);

  const voice = voices.find((v) => v.id === voiceId);
  const busy = Boolean(adding || saving || speaking);

  const refresh = async (select) => {
    try {
      const list = await api('/voice/voices');
      setVoices(list);
      const keep = select || (list.some((v) => v.id === voiceId) ? voiceId : list[0]?.id || '');
      setVoiceId(keep);
    } catch (err) {
      setErrorMsg(err.message);
    }
  };

  useEffect(() => {
    refresh();
    return () => clearInterval(timer.current);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => save('voice.selected', voiceId), [voiceId]);
  useEffect(() => save('voice.sampleLang', sampleLang), [sampleLang]);
  useEffect(() => save('voice.lang', lang), [lang]);
  useEffect(() => save('voice.text', text), [text]);
  useEffect(() => setEditing(false), [voiceId]);

  const addVoice = async (blob, filename) => {
    setErrorMsg(null);
    setAdding('Uploading…');
    try {
      const form = new FormData();
      form.append('file', blob, filename);
      form.append('name', newName.trim());
      form.append('language', sampleLang);
      form.append('clean', clean ? 'true' : 'false');
      const { job } = await api('/voice/voices', { method: 'POST', body: form });
      const meta = await waitForJob(job, (step) => setAdding(step || 'Working…'));
      setNewName('');
      await refresh(meta.id);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setAdding(null);
    }
  };

  const handleFile = (e) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (file) addVoice(file, file.name);
  };

  const startRecording = async () => {
    setErrorMsg(null);
    try {
      recorder.current = new WavAudioRecorder();
      await recorder.current.start();
      setRecording(true);
      setRecordSeconds(0);
      timer.current = setInterval(() => setRecordSeconds((s) => s + 1), 1000);
    } catch {
      setErrorMsg('Microphone access was denied or is not available. Allow the microphone and try again.');
    }
  };

  const stopRecording = async () => {
    clearInterval(timer.current);
    setRecording(false);
    const blob = await recorder.current.stop();
    addVoice(blob, 'recording.wav');
  };

  const startEdit = () => {
    setEditName(voice.name);
    setEditText(voice.ref_text || '');
    setEditing(true);
  };

  const saveEdit = async () => {
    setErrorMsg(null);
    setSaving('Saving…');
    try {
      const data = await api(`/voice/voices/${voice.id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: editName, ref_text: editText }),
      });
      if (data.job) await waitForJob(data.job, (step) => setSaving(step || 'Working…'));
      setEditing(false);
      await refresh(voice.id);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setSaving(null);
    }
  };

  const deleteVoice = async () => {
    if (!window.confirm(`Delete the voice "${voice.name}"? This cannot be undone.`)) return;
    setErrorMsg(null);
    try {
      await api(`/voice/voices/${voice.id}`, { method: 'DELETE' });
      await refresh('');
    } catch (err) {
      setErrorMsg(err.message);
    }
  };

  const generate = async () => {
    setErrorMsg(null);
    setResults(null);
    setSpeaking('Starting…');
    setElapsed(0);
    const started = Date.now();
    const tick = setInterval(() => setElapsed(Math.round((Date.now() - started) / 1000)), 1000);
    try {
      const { job } = await api('/voice/speak', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ voice_id: voiceId, text, language: lang, speed, takes }),
      });
      const result = await waitForJob(job, (step, j) => {
        setSpeaking(step || 'Working…');
        if (j.result) setResults({ ...j.result, voiceName: voice?.name, text });
      });
      setResults({ ...result, voiceName: voice?.name, text });
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      clearInterval(tick);
      setSpeaking(null);
    }
  };

  const urduScript = /[؀-ۿ]/.test(text);

  return (
    <>
      {errorMsg && (
        <div className="error-banner">
          <AlertCircle size={20} />
          <span>{errorMsg}</span>
        </div>
      )}

      <div className="studio-grid">
        {/* Step 1: Voices */}
        <div className="card">
          <div className="card-header">
            <span className="step-tag">Step 1</span>
            <span className="card-title">Choose a Voice</span>
          </div>

          {voices.length > 0 ? (
            <div className="vs-voice-list">
              {voices.map((v) => (
                <button
                  key={v.id}
                  className={`vs-voice ${v.id === voiceId ? 'active' : ''}`}
                  onClick={() => setVoiceId(v.id)}
                  disabled={busy}
                >
                  <UserRound size={16} />
                  <span className="vs-voice-name">{v.name}</span>
                  <span className="vs-voice-meta">{v.sample_seconds}s · {v.sample_language === 'ur' ? 'Urdu' : v.sample_language === 'en' ? 'English' : v.sample_language}</span>
                </button>
              ))}
            </div>
          ) : (
            <p className="dub-note">No saved voices yet. Add one below.</p>
          )}

          {voice && (
            <div className="form-group">
              <label className="form-label">
                <span>Sample of {voice.name}</span>
                <span style={{ display: 'flex', gap: '0.5rem' }}>
                  {!editing && (
                    <button className="dub-fit-btn" onClick={startEdit} disabled={busy}>
                      <Pencil size={13} /> Edit
                    </button>
                  )}
                  <button className="dub-fit-btn" onClick={deleteVoice} disabled={busy}>
                    <Trash2 size={13} /> Delete
                  </button>
                </span>
              </label>
              <div className="audio-player-wrapper">
                <audio controls src={`/voice/voices/${voice.id}/sample`} key={voice.id} />
              </div>
              {editing ? (
                <>
                  <input className="text-input" value={editName} onChange={(e) => setEditName(e.target.value)}
                         placeholder="Name" maxLength={60} />
                  <textarea className="text-input" rows={3} value={editText} onChange={(e) => setEditText(e.target.value)}
                            dir={/[؀-ۿ]/.test(editText) ? 'rtl' : 'ltr'} />
                  <p className="dub-note">
                    These are the words heard in the sample. Fix any mistakes: the voice is copied best when they match exactly.
                  </p>
                  <div style={{ display: 'flex', gap: '0.5rem' }}>
                    <button className="dub-fit-btn" onClick={saveEdit} disabled={Boolean(saving)}>
                      {saving ? <div className="spinner"></div> : <CheckCircle2 size={13} />} {saving || 'Save'}
                    </button>
                    <button className="dub-fit-btn" onClick={() => setEditing(false)} disabled={Boolean(saving)}>Cancel</button>
                  </div>
                </>
              ) : (
                <p className="dub-note" dir={/[؀-ۿ]/.test(voice.ref_text || '') ? 'rtl' : 'ltr'}>
                  Heard in the sample: “{voice.ref_text}”
                </p>
              )}
            </div>
          )}

          <div className="form-group vs-add">
            <label className="form-label"><span>Add a new voice</span></label>
            <input className="text-input" value={newName} onChange={(e) => setNewName(e.target.value)}
                   placeholder="Name, e.g. Bilal" maxLength={60} disabled={busy || recording} />
            <div className="vs-row">
              <span>Language spoken in the sample</span>
              <select className="language-select" value={sampleLang} onChange={(e) => setSampleLang(e.target.value)}
                      disabled={busy || recording}>
                <option value="ur">Urdu</option>
                <option value="en">English</option>
                <option value="auto">Detect automatically</option>
              </select>
            </div>
            <label className="dub-toggle">
              <input type="checkbox" checked={clean} onChange={(e) => setClean(e.target.checked)} disabled={busy || recording} />
              Remove background music or noise first (slower; not needed for clean voice notes)
            </label>

            <div className="vs-row">
              <input type="file" id="voice-sample" style={{ display: 'none' }} onChange={handleFile}
                     accept="audio/*,video/*,.ogg,.opus,.mp3,.m4a,.wav,.aac,.amr" disabled={busy || recording} />
              <label htmlFor="voice-sample" className={`vs-action ${busy || recording ? 'disabled' : ''}`}>
                <Upload size={16} /> Upload sample
              </label>
              {recording ? (
                <button className="vs-action recording" onClick={stopRecording}>
                  <Square size={16} /> Stop ({recordSeconds}s)
                </button>
              ) : (
                <button className="vs-action" onClick={startRecording} disabled={busy}>
                  <Mic size={16} /> Record
                </button>
              )}
            </div>
            {adding && (
              <p className="dub-note"><span className="spinner" style={{ display: 'inline-block' }}></span> {adding}</p>
            )}
            <p className="dub-note">
              10–30 seconds of one person talking clearly, no music or other voices. A WhatsApp voice note (.ogg) works.
              The mood of the sample carries into everything the voice says.
            </p>
          </div>
        </div>

        {/* Step 2: Say anything */}
        <div className="card">
          <div className="card-header">
            <span className="step-tag">Step 2</span>
            <span className="card-title">Type What They Should Say</span>
          </div>

          <div className="vs-row">
            <span>Speak in</span>
            <select className="language-select" value={lang} onChange={(e) => setLang(e.target.value)} disabled={busy}>
              <option value="en">English</option>
              <option value="ur">Urdu (write in اردو script)</option>
            </select>
          </div>

          <div className="form-group">
            <label className="form-label">
              <span>Text</span>
              <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>{text.length} / 3000</span>
            </label>
            <textarea
              className="text-input"
              rows={6}
              value={text}
              maxLength={3000}
              dir={urduScript ? 'rtl' : 'ltr'}
              onChange={(e) => setText(e.target.value)}
              placeholder={lang === 'ur' ? 'یہاں اردو میں لکھیں…' : 'Type anything for the voice to say…'}
              disabled={busy}
            />
            {lang === 'ur' && text.trim() && !urduScript && (
              <p className="dub-note">Urdu must be written in Urdu script (اردو), not Roman Urdu.</p>
            )}
            <p className="dub-note">
              Short sentences sound most natural. Commas and full stops make pauses.
            </p>
          </div>

          <div className="vs-row">
            <span>Speed: {speed.toFixed(2)}×</span>
            <input type="range" min="0.8" max="1.2" step="0.05" value={speed} className="accent-range-slider"
                   onChange={(e) => setSpeed(Number(e.target.value))} disabled={busy} style={{ flex: 1 }} />
          </div>
          <div className="vs-row">
            <span>Takes</span>
            <select className="language-select" value={takes} onChange={(e) => setTakes(Number(e.target.value))} disabled={busy}>
              <option value={1}>1</option>
              <option value={2}>2 (pick the best)</option>
              <option value={3}>3 (pick the best)</option>
            </select>
          </div>

          <button
            className="generate-btn"
            onClick={generate}
            disabled={busy || recording || !voice || !text.trim() || (lang === 'ur' && !urduScript)}
          >
            {speaking ? (
              <>
                <div className="spinner"></div>
                <span>{speaking} ({elapsed}s)</span>
              </>
            ) : (
              <>
                <Sparkles size={18} />
                <span>{voice ? `Speak in ${voice.name}'s voice` : 'Choose a voice first'}</span>
              </>
            )}
          </button>
          <p className="dub-note">
            On this computer's processor each take takes about 1–2 minutes (longer the first time, while the model loads).
            Use only your own voice or the voice of someone who agreed, and never present it as a real recording of them.
          </p>

          {results?.takes?.length > 0 && (
            <div className="vs-results">
              {results.takes.map((t) => (
                <div className="form-group" key={t.take}>
                  <label className="form-label">
                    <span><CheckCircle2 size={15} color="#34d399" /> Take {t.take} · {t.seconds}s</span>
                  </label>
                  <div className="audio-player-wrapper">
                    <audio controls src={t.mp3} />
                  </div>
                  <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap' }}>
                    <a href={t.mp3} download className="download-link"><Download size={14} /> MP3</a>
                    <a href={t.ogg} download className="download-link"><Download size={14} /> WhatsApp voice note (OGG)</a>
                    <a href={t.wav} download className="download-link"><Download size={14} /> WAV</a>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </>
  );
}
