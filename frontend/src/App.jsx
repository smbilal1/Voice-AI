import React, { useState, useEffect, useRef } from 'react';
import {
  Mic,
  Square,
  Upload,
  Globe2,
  Sparkles,
  Download,
  Volume2,
  Activity,
  CheckCircle2,
  AlertCircle,
  Sliders,
  Languages,
  ArrowRight,
  ShieldCheck,
  RefreshCw,
  Compass,
  Film,
  AudioLines,
  Scissors
} from 'lucide-react';
import { WavAudioRecorder } from './utils/audioRecorder';
import DubbingStudio from './DubbingStudio';
import VoiceStudio from './VoiceStudio';
import ClippingStudio from './ClippingStudio';

const DEFAULT_LANGUAGES = [
  { code: 'es', name: 'Spanish', flag: '🇪🇸', sample: 'Hola, este es un ejemplo de clonación de voz con la misma emoción y tono.' },
  { code: 'hi', name: 'Hindi', flag: '🇮🇳', sample: 'नमस्ते, यह एक ही आवाज़ और लहजे में भाषा अनुवाद का एक उदाहरण है।' },
  { code: 'fr', name: 'French', flag: '🇫🇷', sample: 'Bonjour, ceci est un exemple de clonage vocal conservant la même voix et le même ton.' },
  { code: 'de', name: 'German', flag: '🇩🇪', sample: 'Hallo, dies ist ein Beispiel für das Klonen von Stimmen mit demselben Tonfall.' },
  { code: 'it', name: 'Italian', flag: '🇮🇹', sample: 'Ciao, questo è un esempio di clonazione vocale con la stessa voce e intonazione.' },
  { code: 'pt', name: 'Portuguese', flag: '🇵🇹', sample: 'Olá, este é um exemplo de clonagem de voz preservando a identidade vocal.' },
  { code: 'ja', name: 'Japanese', flag: '🇯🇵', sample: 'こんにちは、これは同じ声とトーンで言語を変換するデモです。' },
  { code: 'zh-cn', name: 'Chinese', flag: '🇨🇳', sample: '你好，这是使用相同声音和语调消除语言障碍的语音克隆。' },
  { code: 'ru', name: 'Russian', flag: '🇷🇺', sample: 'Привет, это пример клонирования голоса с сохранением интонации и тембра.' },
  { code: 'ar', name: 'Arabic', flag: '🇸🇦', sample: 'مرحباً، هذا مثال على استنساخ الصوت بنفس النبرة والهوية الصوتية.' },
  { code: 'tr', name: 'Turkish', flag: '🇹🇷', sample: 'Merhaba, bu aynı ses tonunu koruyarak yapılan bir ses klonlama örneğidir.' },
  { code: 'ko', name: 'Korean', flag: '🇰🇷', sample: '안녕하세요, 같은 목소리와 억양으로 언어 장벽을 없애는 데모입니다.' },
  { code: 'nl', name: 'Dutch', flag: '🇳🇱', sample: 'Hallo, dit is een voorbeeld van stemklonen met behoud van dezelfde toon.' },
  { code: 'pl', name: 'Polish', flag: '🇵🇱', sample: 'Cześć, to jest przykład klonowania głosu z zachowaniem tej samej barwy.' },
  { code: 'cs', name: 'Czech', flag: '🇨🇿', sample: 'Ahoj, toto je ukázka klonování hlasu se zachováním tónu.' },
  { code: 'hu', name: 'Hungarian', flag: '🇭🇺', sample: 'Szia, ez egy hangklónozási bemutató ugyanazzal a hangszínnel.' },
  { code: 'en', name: 'English', flag: '🇺🇸', sample: 'Hello, this is a demonstration of voice cloning with the exact same tone and emotion.' }
];

const DEFAULT_ACCENTS = [
  {
    id: "us",
    name: "General American",
    flag: "🇺🇸",
    region: "United States",
    tagline: "Born in New York / California",
    description: "Crisp American phonetics, rhotic cadence, and natural modern inflection."
  },
  {
    id: "uk",
    name: "British English (RP)",
    flag: "🇬🇧",
    region: "United Kingdom",
    tagline: "Born in London / Oxford",
    description: "Distinguished non-rhotic vowels, melodic British phrasing, and elegance."
  },
  {
    id: "aus",
    name: "Australian English",
    flag: "🇦🇺",
    region: "Australia",
    tagline: "Born in Sydney / Melbourne",
    description: "Relaxed open vowels, friendly rising inflection, and natural Australian cadence."
  },
  {
    id: "can",
    name: "Canadian English",
    flag: "🇨🇦",
    region: "Canada",
    tagline: "Born in Toronto / Vancouver",
    description: "Smooth North American rhythm with distinctive Canadian diphthongs."
  },
  {
    id: "original",
    name: "Original Accent",
    flag: "🌐",
    region: "Direct Mirror",
    tagline: "Your natural speaking accent",
    description: "Preserves your exact native speech habits and regional pronunciation."
  }
];

export default function App() {
  // Studio Mode: 'accent_conversion' (core feature) | 'multilingual_dub' | 'video_dub'
  const [studioMode, setStudioMode] = useState(() => {
    try {
      return localStorage.getItem('studioMode') || 'accent_conversion';
    } catch {
      return 'accent_conversion';
    }
  });

  // Input Tabs
  const [inputTab, setInputTab] = useState('record'); // 'record' | 'upload'

  // Recording State
  const [isRecording, setIsRecording] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const recorderRef = useRef(null);
  const timerIntervalRef = useRef(null);

  // Audio Data
  const [audioBlob, setAudioBlob] = useState(null);
  const [audioUrl, setAudioUrl] = useState(null);
  const [voiceMetrics, setVoiceMetrics] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);

  // Speech Recognition & Translation
  const [spokenText, setSpokenText] = useState('');
  const [englishMeaning, setEnglishMeaning] = useState('');

  // Accent Transformation Parameters
  const [accents, setAccents] = useState(DEFAULT_ACCENTS);
  const [selectedAccent, setSelectedAccent] = useState('us');
  const [accentStrength, setAccentStrength] = useState(100); // 0 to 100

  // Languages & Script
  const [languages, setLanguages] = useState(DEFAULT_LANGUAGES);
  const [selectedLang, setSelectedLang] = useState('en');
  const [targetScript, setTargetScript] = useState('Hello, my name is Bilal and this is how I would sound if I was born in an English speaking country.');

  // Backend Health & Status
  const [backendStatus, setBackendStatus] = useState({
    connected: false,
    modelReady: false,
    device: 'cpu'
  });

  // Generation State
  const [isGenerating, setIsGenerating] = useState(false);
  const [generationTime, setGenerationTime] = useState(0);
  const [dubbedResult, setDubbedResult] = useState(null);
  const [errorMsg, setErrorMsg] = useState(null);

  // Clipping's "Review lines in Video Dubbing": open that dubbing job in its tab.
  const openDubJob = (jobId) => {
    try {
      localStorage.setItem('dub.lastJob', jobId);
    } catch {
      /* ignore */
    }
    setStudioMode('video_dub');
  };

  // Poll backend health status. Video dubbing uses its own server (port 9001), so the
  // voice backend (port 9000) is not polled there; it may not even be running.
  useEffect(() => {
    if (studioMode === 'video_dub' || studioMode === 'voice_studio' || studioMode === 'clipping') return undefined;
    const checkHealth = () => {
      fetch('/api/health')
        .then((res) => res.json())
        .then((data) => {
          setBackendStatus({
            connected: true,
            modelReady: Boolean(data.model_ready),
            device: data.device || 'cpu'
          });
        })
        .catch(() => {
          setBackendStatus((prev) => ({ ...prev, connected: false }));
        });
    };

    checkHealth();
    const interval = setInterval(checkHealth, backendStatus.connected ? 3000 : 10000);
    return () => clearInterval(interval);
  }, [studioMode, backendStatus.connected]);

  // Remember the open tab across reloads.
  useEffect(() => {
    try {
      localStorage.setItem('studioMode', studioMode);
    } catch {
      /* storage blocked: fine */
    }
  }, [studioMode]);

  // Sync accents & languages from backend
  useEffect(() => {
    if (studioMode === 'video_dub' || studioMode === 'voice_studio' || studioMode === 'clipping'
      || !backendStatus.connected) return;
    fetch('/api/accents')
      .then((res) => res.json())
      .then((data) => {
        if (data.accents && data.accents.length > 0) setAccents(data.accents);
      })
      .catch(() => {});

    fetch('/api/languages')
      .then((res) => res.json())
      .then((data) => {
        if (data.languages && data.languages.length > 0) setLanguages(data.languages);
      })
      .catch(() => {});
  }, [studioMode, backendStatus.connected]);

  // Update sample text when language changes (in multilingual dub mode)
  const handleLanguageChange = (code) => {
    setSelectedLang(code);
    const langObj = languages.find((l) => l.code === code);
    if (langObj && (!targetScript || languages.some((l) => l.sample === targetScript))) {
      setTargetScript(langObj.sample);
    }
  };

  // Start Recording
  const startRecording = async () => {
    try {
      setErrorMsg(null);
      recorderRef.current = new WavAudioRecorder();
      await recorderRef.current.start();
      setIsRecording(true);
      setRecordingSeconds(0);

      timerIntervalRef.current = setInterval(() => {
        setRecordingSeconds((prev) => prev + 1);
      }, 1000);
    } catch (err) {
      console.error('Microphone error:', err);
      setErrorMsg('Microphone access denied or not available. Please allow mic permission.');
    }
  };

  // Stop Recording
  const stopRecording = async () => {
    if (!recorderRef.current || !isRecording) return;
    clearInterval(timerIntervalRef.current);
    setIsRecording(false);

    try {
      const wavBlob = await recorderRef.current.stop();
      const localUrl = URL.createObjectURL(wavBlob);
      setAudioBlob(wavBlob);
      setAudioUrl(localUrl);

      // Transcribe speech, translate meaning to English & analyze voice
      processVoiceAudio(wavBlob);
    } catch (err) {
      console.error('Failed to process recording:', err);
      setErrorMsg('Error processing recorded audio.');
    }
  };

  // Handle File Upload
  const handleFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setErrorMsg(null);
    const localUrl = URL.createObjectURL(file);
    setAudioBlob(file);
    setAudioUrl(localUrl);
    processVoiceAudio(file);
  };

  // Process voice: Transcribe, Translate meaning, and extract acoustic parameters
  const processVoiceAudio = async (blob) => {
    setIsAnalyzing(true);
    setVoiceMetrics(null);
    setSpokenText('');
    setEnglishMeaning('');

    const formData = new FormData();
    formData.append('audio', blob, 'sample.wav');

    try {
      const res = await fetch('/api/transcribe-and-translate', {
        method: 'POST',
        body: formData,
      });
      const data = await res.json();
      if (data.success) {
        if (data.spoken_text) setSpokenText(data.spoken_text);
        if (data.english_meaning) {
          setEnglishMeaning(data.english_meaning);
          // Auto-populate target script with English meaning
          setTargetScript(data.english_meaning);
        }
        if (data.metrics) {
          setVoiceMetrics(data.metrics);
        }
      }
    } catch (err) {
      console.warn('Speech processing warning:', err);
    } finally {
      setIsAnalyzing(false);
    }
  };

  // Synthesize Script
  const handleGenerate = async () => {
    if (!audioBlob) {
      setErrorMsg('Please record or upload a voice sample first.');
      return;
    }
    if (!targetScript.trim()) {
      setErrorMsg('Please enter or transcribe a sentence to synthesize.');
      return;
    }

    setErrorMsg(null);
    setIsGenerating(true);
    setDubbedResult(null);

    const startTime = Date.now();
    const interval = setInterval(() => {
      setGenerationTime(Math.floor((Date.now() - startTime) / 1000));
    }, 1000);

    const formData = new FormData();
    formData.append('audio', audioBlob, 'reference.wav');
    formData.append('text', targetScript.trim());

    if (studioMode === 'accent_conversion') {
      formData.append('language', 'en');
      formData.append('accent', selectedAccent);
      formData.append('accent_strength', (accentStrength / 100).toString());
    } else {
      formData.append('language', selectedLang);
      formData.append('accent', 'original');
      formData.append('accent_strength', '0.0');
    }

    try {
      const res = await fetch('/api/clone-voice', {
        method: 'POST',
        body: formData,
      });

      if (!res.ok) {
        const errorData = await res.json().catch(() => ({}));
        throw new Error(errorData.detail || 'Voice synthesis failed.');
      }

      const result = await res.json();
      setDubbedResult(result);
    } catch (err) {
      console.error('Synthesis error:', err);
      setErrorMsg(err.message || 'Error generating voice.');
    } finally {
      clearInterval(interval);
      setIsGenerating(false);
    }
  };

  const formatTimer = (sec) => {
    const mins = Math.floor(sec / 60);
    const remaining = sec % 60;
    return `${mins}:${remaining < 10 ? '0' : ''}${remaining}`;
  };

  const currentAccent = accents.find((a) => a.id === selectedAccent) || accents[0];

  return (
    <div className="container">
      {/* Studio Header */}
      <header className="header">
        <div className="logo-group">
          <div className="logo-badge">
            <Sparkles size={24} color="#fff" />
          </div>
          <div className="title-group">
            <h1>VocalMorph AI Studio</h1>
            <p>Timbre-Preserving Accent Conversion & Cross-Lingual Voice Studio</p>
          </div>
        </div>

        {studioMode !== 'voice_studio' && studioMode !== 'clipping' && (
        <div className={`status-badge ${!backendStatus.connected ? 'offline' : !backendStatus.modelReady ? 'loading' : 'ready'}`}>
          <span className={`status-dot ${!backendStatus.connected ? 'offline' : !backendStatus.modelReady ? 'loading' : 'ready'}`}></span>
          <span>
            {!backendStatus.connected
              ? 'Backend Offline (Port 9000)'
              : !backendStatus.modelReady
              ? 'XTTS-v2 Initializing Model...'
              : `XTTS-v2 Ready (${backendStatus.device.toUpperCase()})`}
          </span>
        </div>
        )}
      </header>

      {/* Feature Mode Switcher */}
      <div className="mode-switcher-container">
        <button
          className={`mode-pill ${studioMode === 'accent_conversion' ? 'active' : ''}`}
          onClick={() => {
            setStudioMode('accent_conversion');
            setSelectedLang('en');
          }}
        >
          <Compass size={18} />
          <div>
            <span className="mode-pill-title">Native Accent Conversion</span>
            <span className="mode-pill-desc">"How I would sound if born in US / UK" (Locks your voice tone)</span>
          </div>
        </button>

        <button
          className={`mode-pill ${studioMode === 'multilingual_dub' ? 'active' : ''}`}
          onClick={() => setStudioMode('multilingual_dub')}
        >
          <Languages size={18} />
          <div>
            <span className="mode-pill-title">Cross-Lingual Dubbing</span>
            <span className="mode-pill-desc">Synthesize your voice in 17 world languages</span>
          </div>
        </button>

        <button
          className={`mode-pill ${studioMode === 'video_dub' ? 'active' : ''}`}
          onClick={() => setStudioMode('video_dub')}
        >
          <Film size={18} />
          <div>
            <span className="mode-pill-title">Video Dubbing (Urdu)</span>
            <span className="mode-pill-desc">Upload a clip, get MP3 + Urdu subtitles, then an Urdu dub in the original voices</span>
          </div>
        </button>
        <button
          className={`mode-pill ${studioMode === 'voice_studio' ? 'active' : ''}`}
          onClick={() => setStudioMode('voice_studio')}
        >
          <AudioLines size={18} />
          <div>
            <span className="mode-pill-title">Voice Studio</span>
            <span className="mode-pill-desc">Save a voice once, then make it say anything you type (OmniVoice)</span>
          </div>
        </button>
        <button
          className={`mode-pill ${studioMode === 'clipping' ? 'active' : ''}`}
          onClick={() => setStudioMode('clipping')}
        >
          <Scissors size={18} />
          <div>
            <span className="mode-pill-title">Clipping</span>
            <span className="mode-pill-desc">AI finds the best short clips in a long video; dub them and add styled subtitles</span>
          </div>
        </button>
      </div>

      {studioMode === 'video_dub' ? <DubbingStudio /> : studioMode === 'voice_studio' ? <VoiceStudio />
        : studioMode === 'clipping' ? <ClippingStudio onOpenDub={openDubJob} /> : (<>

      {/* Error Banner */}
      {errorMsg && (
        <div className="error-banner">
          <AlertCircle size={20} />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* Main Studio Grid */}
      <div className="studio-grid">
        {/* Step 1: Input Voice */}
        <div className="card">
          <div className="card-header">
            <span className="step-tag">Step 1</span>
            <span className="card-title">
              <Mic size={18} color="#818cf8" />
              Source Voice
            </span>
          </div>

          <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
            Speak in your native language (e.g. Urdu, Hindi, English). Our AI extracts your biological vocal timbre and automatically understands the meaning.
          </p>

          <div className="input-tabs">
            <button
              className={`tab-btn ${inputTab === 'record' ? 'active' : ''}`}
              onClick={() => setInputTab('record')}
            >
              <Mic size={16} /> Record Mic
            </button>
            <button
              className={`tab-btn ${inputTab === 'upload' ? 'active' : ''}`}
              onClick={() => setInputTab('upload')}
            >
              <Upload size={16} /> Upload Audio
            </button>
          </div>

          {inputTab === 'record' ? (
            <div className={`recorder-box ${isRecording ? 'recording' : ''}`}>
              <button
                className={`mic-circle-btn ${isRecording ? 'recording' : ''}`}
                onClick={isRecording ? stopRecording : startRecording}
              >
                {isRecording ? <Square size={26} /> : <Mic size={28} />}
              </button>

              <div>
                <div className="timer-text">{formatTimer(recordingSeconds)}</div>
                <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginTop: '0.3rem' }}>
                  {isRecording
                    ? 'Recording... speak naturally (e.g. "Mera naam Bilal hai")'
                    : 'Click microphone to record your voice'}
                </p>
              </div>
            </div>
          ) : (
            <div className="recorder-box" style={{ cursor: 'pointer' }}>
              <input
                type="file"
                accept="audio/*"
                id="audio-upload"
                style={{ display: 'none' }}
                onChange={handleFileUpload}
              />
              <label htmlFor="audio-upload" style={{ cursor: 'pointer', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '0.75rem' }}>
                <div className="mic-circle-btn" style={{ width: '56px', height: '56px' }}>
                  <Upload size={22} />
                </div>
                <div>
                  <p style={{ fontWeight: 600 }}>Choose an audio file</p>
                  <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>WAV, MP3, or M4A (5–15 seconds)</p>
                </div>
              </label>
            </div>
          )}

          {/* Reference Audio Player */}
          {audioUrl && (
            <div className="audio-player-wrapper">
              <Volume2 size={20} color="#818cf8" />
              <audio controls src={audioUrl} />
            </div>
          )}

          {/* Speech-to-Meaning Detection Display */}
          {(isAnalyzing || spokenText || englishMeaning) && (
            <div className="speech-understanding-box">
              <div className="box-header">
                <Sparkles size={16} color="#818cf8" />
                <span className="box-title">Spoken Meaning & Speech Understanding</span>
              </div>

              {isAnalyzing ? (
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', color: 'var(--text-muted)', fontSize: '0.85rem', padding: '0.5rem 0' }}>
                  <RefreshCw size={16} className="spin-icon" />
                  <span>Transcribing speech & translating meaning to English...</span>
                </div>
              ) : (
                <div className="meaning-cards">
                  {spokenText && (
                    <div className="meaning-row">
                      <span className="meaning-label">🗣️ What You Said:</span>
                      <span className="meaning-value original">"{spokenText}"</span>
                    </div>
                  )}
                  {englishMeaning && (
                    <div className="meaning-row">
                      <span className="meaning-label">🌐 Meaning in English:</span>
                      <span className="meaning-value translated">"{englishMeaning}"</span>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Voice Parameter Diagnostics */}
          <div style={{ marginTop: '0.25rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.75rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <Activity size={16} color="#818cf8" />
                <span style={{ fontSize: '0.825rem', fontWeight: 700, color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                  Anatomical Voice Identity
                </span>
              </div>
              {voiceMetrics && (
                <span style={{ display: 'flex', alignItems: 'center', gap: '0.3rem', fontSize: '0.75rem', color: '#34d399', fontWeight: 600 }}>
                  <ShieldCheck size={14} /> Timbre Locked
                </span>
              )}
            </div>

            {isAnalyzing ? (
              <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>Analyzing pitch contour & vocal acoustics...</p>
            ) : voiceMetrics ? (
              <div className="metrics-container">
                <div className="metric-pill">
                  <div className="metric-label">Estimated Pitch (F₀)</div>
                  <div className="metric-value">{voiceMetrics.estimated_pitch_hz} Hz</div>
                  <div className="metric-tag">{voiceMetrics.pitch_profile}</div>
                </div>
                <div className="metric-pill">
                  <div className="metric-label">Vocal Tract Clarity</div>
                  <div className="metric-value">{voiceMetrics.clarity_score}%</div>
                  <div className="metric-tag">Duration: {voiceMetrics.duration}s</div>
                </div>
              </div>
            ) : (
              <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
                Provide a voice sample above to view acoustic parameter diagnostics.
              </p>
            )}
          </div>
        </div>

        {/* Step 2: Target Accent & Script */}
        <div className="card">
          <div className="card-header">
            <span className="step-tag">Step 2</span>
            <span className="card-title">
              {studioMode === 'accent_conversion' ? (
                <>
                  <Compass size={18} color="#818cf8" />
                  Target Native Dialect & Script
                </>
              ) : (
                <>
                  <Globe2 size={18} color="#818cf8" />
                  Target Language & Script
                </>
              )}
            </span>
          </div>

          {studioMode === 'accent_conversion' ? (
            <>
              {/* Native Dialect Selector */}
              <div className="form-group">
                <label className="form-label">
                  <span>If I was born in... (Select Native Dialect)</span>
                  <span style={{ color: '#818cf8', fontSize: '0.8rem', fontWeight: 600 }}>
                    Locks Tone • Changes Accent
                  </span>
                </label>

                <div className="accent-grid">
                  {accents.map((accent) => (
                    <div
                      key={accent.id}
                      className={`accent-card ${selectedAccent === accent.id ? 'active' : ''}`}
                      onClick={() => setSelectedAccent(accent.id)}
                    >
                      <div className="accent-card-header">
                        <span className="accent-flag">{accent.flag}</span>
                        <span className="accent-name">{accent.name}</span>
                      </div>
                      <p className="accent-tagline">{accent.tagline}</p>
                    </div>
                  ))}
                </div>
              </div>

              {/* Accent Transformation Slider */}
              <div className="form-group">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <label className="form-label" style={{ marginBottom: 0 }}>
                    <Sliders size={15} color="#818cf8" />
                    <span>Native Dialect Strength</span>
                  </label>
                  <span className="slider-val-badge">
                    {accentStrength}% {accentStrength === 100 ? 'Full Native' : accentStrength === 0 ? 'Original Accent' : 'Hybrid'}
                  </span>
                </div>

                <input
                  type="range"
                  min="0"
                  max="100"
                  value={accentStrength}
                  onChange={(e) => setAccentStrength(Number(e.target.value))}
                  className="accent-range-slider"
                />

                <div className="slider-labels">
                  <span>0% (Original Accent)</span>
                  <span>50% (International English)</span>
                  <span>100% (Native Born)</span>
                </div>
              </div>
            </>
          ) : (
            /* Multilingual Dub Language Dropdown */
            <div className="form-group">
              <label className="form-label">
                <span>Select Destination Language</span>
                <span style={{ color: 'var(--accent-primary)', fontSize: '0.8rem' }}>17 Languages Supported</span>
              </label>
              <select
                className="language-select"
                value={selectedLang}
                onChange={(e) => handleLanguageChange(e.target.value)}
              >
                {languages.map((lang) => (
                  <option key={lang.code} value={lang.code}>
                    {lang.flag} {lang.name} ({lang.code})
                  </option>
                ))}
              </select>
            </div>
          )}

          {/* Quick Presets */}
          <div className="form-group">
            <label className="form-label">
              <span>Quick Sentence Templates</span>
            </label>
            <div className="preset-pills">
              <button
                className="preset-chip"
                onClick={() => setTargetScript('My name is Bilal and this is how I sound speaking with a native accent.')}
              >
                👋 Self Introduction
              </button>
              <button
                className="preset-chip"
                onClick={() => setTargetScript('Welcome back to the channel. Today we have an incredible announcement for you.')}
              >
                🎥 Video Intro
              </button>
              <button
                className="preset-chip"
                onClick={() => setTargetScript('Thank you for watching this presentation. Feel free to ask any questions below.')}
              >
                🎬 Professional Outro
              </button>
            </div>
          </div>

          {/* Script Input */}
          <div className="form-group">
            <label className="form-label">
              <span>Script to Speak in Your Voice</span>
              <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>{targetScript.length} characters</span>
            </label>
            <textarea
              className="text-input"
              value={targetScript}
              onChange={(e) => setTargetScript(e.target.value)}
              placeholder="Type what you want your voice to say..."
              rows={3}
            />
          </div>

          {/* Synthesize Button */}
          <button
            className="generate-btn"
            disabled={isGenerating || !audioBlob || !targetScript.trim()}
            onClick={handleGenerate}
          >
            {isGenerating ? (
              <>
                <div className="spinner"></div>
                <span>
                  {studioMode === 'accent_conversion'
                    ? `Synthesizing in [${currentAccent.name}] (${generationTime}s)...`
                    : `Synthesizing in [${selectedLang.toUpperCase()}] (${generationTime}s)...`}
                </span>
              </>
            ) : (
              <>
                <Sparkles size={18} />
                <span>
                  {studioMode === 'accent_conversion'
                    ? `Transform Accent to ${currentAccent.name} (Keep My Voice)`
                    : `Synthesize in Same Voice & Tone`}
                </span>
              </>
            )}
          </button>
        </div>

        {/* Step 3: Synthesis Result & Comparison */}
        {dubbedResult && (
          <div className="card result-card">
            <div className="card-header">
              <span className="step-tag" style={{ color: '#34d399' }}>
                <CheckCircle2 size={16} /> Result Ready
              </span>
              <span className="card-title">
                {studioMode === 'accent_conversion'
                  ? 'Native Accent Transformation Comparison'
                  : 'Cross-Lingual Voice Comparison'}
              </span>
            </div>

            <div className="comparison-grid">
              {/* Original Voice */}
              <div className="audio-box">
                <div className="audio-box-title">
                  <Mic size={16} color="#818cf8" />
                  Original Reference Voice (You)
                </div>
                {audioUrl && <audio controls src={audioUrl} style={{ width: '100%' }} />}
                <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                  Biological timbre, pitch register, and throat formants extracted.
                </p>
              </div>

              {/* Transformed Voice */}
              <div className="audio-box" style={{ borderColor: 'rgba(99, 102, 241, 0.5)', background: 'rgba(99, 102, 241, 0.05)' }}>
                <div className="audio-box-title" style={{ color: '#818cf8' }}>
                  <Sparkles size={16} />
                  {dubbedResult.accent_name
                    ? `Your Voice in [${dubbedResult.accent_name}]`
                    : `Synthesized [${dubbedResult.language.toUpperCase()}] Voice`}
                </div>
                <audio controls autoPlay src={dubbedResult.audio_url} style={{ width: '100%' }} />
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '0.25rem' }}>
                  <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                    Generated in {dubbedResult.generation_time}s • Length: {dubbedResult.duration}s
                    {dubbedResult.accent_strength !== undefined && ` • ${dubbedResult.accent_strength}% Native Dialect`}
                  </span>
                  <a
                    href={dubbedResult.audio_url}
                    download={`voice_transformed_${dubbedResult.accent || dubbedResult.language}.wav`}
                    className="download-link"
                  >
                    <Download size={14} /> Download WAV
                  </a>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
      </>)}
    </div>
  );
}
