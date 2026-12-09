import os
import sys
import time
import uuid

# Force UTF-8 on Windows consoles to prevent charmap/cp1252 crash with multilingual text
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts

# Base directories
BASE_DIR = r"D:\Voice-AI-GPU"
MODEL_DIR = os.path.join(BASE_DIR, "xtts_models")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

app = FastAPI(title="VocalMorph AI API", description="Cross-Lingual Parametric Voice Cloning")

# Enable CORS for frontend dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static file serving for audio playback
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")
app.mount("/uploads", StaticFiles(directory=UPLOADS_DIR), name="uploads")

# Global model container
model_container = {
    "model": None,
    "config": None,
    "device": "cpu",
    "speakers": {},
    "is_ready": False,
}

SUPPORTED_LANGUAGES = [
    {"code": "es", "name": "Spanish", "flag": "🇪🇸", "sample": "Hola, este es un ejemplo de clonación de voz con la misma emoción y tono."},
    {"code": "hi", "name": "Hindi", "flag": "🇮🇳", "sample": "नमस्ते, यह एक ही आवाज़ और लहजे में भाषा अनुवाद का एक उदाहरण है।"},
    {"code": "fr", "name": "French", "flag": "🇫🇷", "sample": "Bonjour, ceci est un exemple de clonage vocal conservant la même voix et le même ton."},
    {"code": "de", "name": "German", "flag": "🇩🇪", "sample": "Hallo, dies ist ein Beispiel für das Klonen von Stimmen mit demselben Tonfall."},
    {"code": "it", "name": "Italian", "flag": "🇮🇹", "sample": "Ciao, questo è un esempio di clonazione vocale con la stessa voce e intonazione."},
    {"code": "pt", "name": "Portuguese", "flag": "🇵🇹", "sample": "Olá, este é um exemplo de clonagem de voz preservando a identidade vocal."},
    {"code": "ja", "name": "Japanese", "flag": "🇯🇵", "sample": "こんにちは、これは同じ声とトーンで言語を変換するデモです。"},
    {"code": "zh-cn", "name": "Chinese", "flag": "🇨🇳", "sample": "你好，这是使用相同声音和语调消除语言障碍的语音克隆。"},
    {"code": "ru", "name": "Russian", "flag": "🇷🇺", "sample": "Привет, это пример клонирования голоса с сохранением интонации и тембра."},
    {"code": "ar", "name": "Arabic", "flag": "🇸🇦", "sample": "مرحباً، هذا مثال على استنساخ الصوت بنفس النبرة والهوية الصوتية."},
    {"code": "tr", "name": "Turkish", "flag": "🇹🇷", "sample": "Merhaba, bu aynı ses tonunu koruyarak yapılan bir ses klonlama örneğidir."},
    {"code": "ko", "name": "Korean", "flag": "🇰🇷", "sample": "안녕하세요, 같은 목소리와 억양으로 언어 장벽을 없애는 데모입니다."},
    {"code": "nl", "name": "Dutch", "flag": "🇳🇱", "sample": "Hallo, dit is een voorbeeld van stemklonen met behoud van dezelfde toon."},
    {"code": "pl", "name": "Polish", "flag": "🇵🇱", "sample": "Cześć, to jest przykład klonowania głosu z zachowaniem tej samej barwy."},
    {"code": "cs", "name": "Czech", "flag": "🇨🇿", "sample": "Ahoj, toto je ukázka klonování hlasu se zachováním tónu."},
    {"code": "hu", "name": "Hungarian", "flag": "🇭🇺", "sample": "Szia, ez egy hangklónozási bemutató ugyanazzal a hangszínnel."},
    {"code": "en", "name": "English", "flag": "🇺🇸", "sample": "Hello, this is a demonstration of voice cloning with the exact same tone and emotion."}
]

ACCENT_ANCHORS = [
    {
        "id": "us",
        "name": "General American (US)",
        "flag": "🇺🇸",
        "region": "United States",
        "tagline": "Born in New York / California",
        "description": "Standard American English with crisp articulation and rhotic cadence.",
        "male_speaker": "Damien Black",
        "female_speaker": "Daisy Studious",
    },
    {
        "id": "uk",
        "name": "British English (UK - RP)",
        "flag": "🇬🇧",
        "region": "United Kingdom",
        "tagline": "Born in London / Oxford",
        "description": "Received Pronunciation — distinguished non-rhotic vowels and melodic cadence.",
        "male_speaker": "Andrew Chipper",
        "female_speaker": "Claribel Dervla",
    },
    {
        "id": "aus",
        "name": "Australian English (AUS)",
        "flag": "🇦🇺",
        "region": "Australia",
        "tagline": "Born in Sydney / Melbourne",
        "description": "Natural Australian dialect — upward inflection, relaxed and open vowels.",
        "male_speaker": "Royston Min",
        "female_speaker": "Gracie Wise",
    },
    {
        "id": "can",
        "name": "Canadian English (CA)",
        "flag": "🇨🇦",
        "region": "Canada",
        "tagline": "Born in Toronto / Vancouver",
        "description": "Balanced Canadian English with natural diphthongs and smooth rhythm.",
        "male_speaker": "Craig Gutsy",
        "female_speaker": "Alison Dietlinde",
    },
    {
        "id": "original",
        "name": "Original Accent",
        "flag": "🌐",
        "region": "Direct Clone",
        "tagline": "Your natural speaking accent",
        "description": "Preserves your exact native speech habits and regional pronunciation.",
        "male_speaker": None,
        "female_speaker": None,
    }
]

import threading
import urllib.parse
import urllib.request
import json

whisper_pipeline = None

def get_whisper():
    """Lazily load Whisper tiny for automatic speech recognition on CPU."""
    global whisper_pipeline
    if whisper_pipeline is None:
        print("[ASR] Initializing Whisper ASR pipeline...")
        from transformers import pipeline
        whisper_pipeline = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-tiny",
            device="cpu"
        )
        print("[ASR] Whisper ASR pipeline ready!")
    return whisper_pipeline

def translate_to_english(text: str) -> str:
    """Translates Roman Urdu, Hindi, Urdu script, or foreign text to English."""
    if not text or not text.strip():
        return ""
    clean = text.strip()
    try:
        encoded = urllib.parse.quote(clean)
        url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=auto&tl=en&dt=t&q={encoded}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            chunks = [item[0] for item in data[0] if item and item[0]]
            translated = "".join(chunks).strip()
            if translated:
                return translated[0].upper() + translated[1:]
    except Exception as e:
        print(f"[TRANSLATE WARNING] {e}")
    return clean

def load_xtts_model():
    if model_container["model"] is not None:
        return
    print("[SERVER] Background loading XTTS-v2 model from D:\\Voice-AI\\xtts_models...")
    t0 = time.time()
    try:
        config = XttsConfig()
        config.load_json(os.path.join(MODEL_DIR, "config.json"))

        model = Xtts.init_from_config(config)
        model.load_checkpoint(config, checkpoint_dir=MODEL_DIR, eval=True)

        # CPU on purpose: the 3 GB graphics card is kept free for OmniVoice in dubbing.
        # Set XTTS_ON_GPU=1 to put this server's XTTS on the graphics card instead.
        device = "cuda" if torch.cuda.is_available() and os.environ.get("XTTS_ON_GPU") == "1" else "cpu"
        model.to(device)
        model_container["model"] = model
        model_container["config"] = config
        model_container["device"] = device

        speakers_path = os.path.join(MODEL_DIR, "speakers_xtts.pth")
        if os.path.exists(speakers_path):
            model_container["speakers"] = torch.load(speakers_path, map_location=device)
            print(f"[SERVER] Loaded {len(model_container['speakers'])} native accent anchors.")

        model_container["is_ready"] = True
        print(f"[SERVER] XTTS-v2 model ready on [{device}] in {time.time() - t0:.2f}s!")
    except Exception as e:
        print(f"[SERVER ERROR] Failed to load model: {e}")

@app.on_event("startup")
def startup_event():
    # Load model asynchronously in background thread so server starts instantly
    threading.Thread(target=load_xtts_model, daemon=True).start()

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "model_ready": model_container["is_ready"],
        "device": model_container["device"]
    }

@app.get("/api/languages")
def get_languages():
    return {"languages": SUPPORTED_LANGUAGES}

@app.get("/api/accents")
def get_accents():
    return {"accents": ACCENT_ANCHORS}

def extract_voice_metrics(wav_path: str):
    """Extract acoustic parameters (pitch estimate, energy, cadence) from audio."""
    data, sr = sf.read(wav_path)
    if data.ndim > 1:
        data = np.mean(data, axis=1)

    duration = len(data) / sr
    rms = float(np.sqrt(np.mean(data**2)))
    peak = float(np.max(np.abs(data)))
    
    # Estimate pitch via simple autocorrelation
    # Autocorrelation over a centered 1-second slice
    mid_start = int(len(data) * 0.25)
    mid_end = int(len(data) * 0.75)
    slice_data = data[mid_start:mid_end] if len(data) > sr else data
    
    corr = np.correlate(slice_data, slice_data, mode='full')
    corr = corr[len(corr)//2:]
    
    # Range of interest: 70Hz to 400Hz
    min_lag = int(sr / 400)
    max_lag = int(sr / 70)
    
    pitch_hz = 150.0  # default fallback
    if len(corr) > max_lag:
        peak_idx = min_lag + np.argmax(corr[min_lag:max_lag])
        if corr[peak_idx] > 0.3 * corr[0]:
            pitch_hz = float(sr / peak_idx)

    # Classify pitch profile
    if pitch_hz < 130:
        pitch_profile = "Deep / Resonant Tone"
    elif pitch_hz < 210:
        pitch_profile = "Balanced Mid-Tone"
    else:
        pitch_profile = "High / Expressive Tone"

    return {
        "duration": round(duration, 2),
        "sample_rate": sr,
        "rms_energy": round(rms, 4),
        "peak_amplitude": round(peak, 2),
        "estimated_pitch_hz": round(pitch_hz, 1),
        "pitch_profile": pitch_profile,
        "clarity_score": round(min(100.0, max(60.0, (1.0 - (rms / (peak + 1e-5))) * 100)), 1)
    }

@app.post("/api/analyze-voice")
async def analyze_voice(audio: UploadFile = File(...)):
    """Analyze acoustic parameters of an uploaded or recorded voice sample."""
    file_id = str(uuid.uuid4())[:8]
    ext = os.path.splitext(audio.filename)[1] or ".wav"
    file_path = os.path.join(UPLOADS_DIR, f"input_{file_id}{ext}")

    content = await audio.read()
    with open(file_path, "wb") as f:
        f.write(content)

    try:
        metrics = extract_voice_metrics(file_path)
        return {
            "success": True,
            "filename": f"input_{file_id}{ext}",
            "audio_url": f"/uploads/input_{file_id}{ext}",
            "metrics": metrics
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Audio analysis failed: {str(e)}")

@app.post("/api/transcribe-and-translate")
async def transcribe_and_translate(audio: UploadFile = File(...)):
    """Transcribes user speech (any language / Urdu / Hindi / etc.) and extracts English meaning."""
    file_id = str(uuid.uuid4())[:8]
    ext = os.path.splitext(audio.filename)[1] or ".wav"
    input_path = os.path.join(UPLOADS_DIR, f"speech_{file_id}{ext}")

    content = await audio.read()
    with open(input_path, "wb") as f:
        f.write(content)

    spoken_text = ""
    english_meaning = ""
    try:
        asr = get_whisper()
        res = asr(input_path)
        spoken_text = res.get("text", "").strip()
        print(f"[ASR] Detected user speech: '{spoken_text}'")

        # Translate meaning into natural English (e.g. 'mera naam bilal hai' -> 'My name is Bilal')
        if spoken_text:
            english_meaning = translate_to_english(spoken_text)
            print(f"[TRANSLATE] Meaning in English: '{english_meaning}'")
    except Exception as e:
        print(f"[ASR/TRANSLATE ERROR] {e}")

    try:
        metrics = extract_voice_metrics(input_path)
    except Exception:
        metrics = None

    return {
        "success": True,
        "spoken_text": spoken_text,
        "english_meaning": english_meaning or spoken_text,
        "audio_url": f"/uploads/speech_{file_id}{ext}",
        "metrics": metrics
    }

@app.post("/api/clone-voice")
async def clone_voice(
    audio: UploadFile = File(...),
    text: str = Form(...),
    language: str = Form("en"),
    accent: str = Form("us"),
    accent_strength: float = Form(1.0)
):
    """
    Extracts vocal timbre (pitch, formants, resonance) from user's voice sample.
    If accent != 'original' and language == 'en':
      Performs Latent Decoupling:
      - Uses user's speaker embedding (100% biological voice identity & pitch)
      - Blends native accent prosody latent (US/UK/AUS/CA) based on accent_strength
    """
    if not model_container["is_ready"]:
        load_xtts_model()

    if not text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    file_id = str(uuid.uuid4())[:8]
    ext = os.path.splitext(audio.filename)[1] or ".wav"
    input_path = os.path.join(UPLOADS_DIR, f"ref_{file_id}{ext}")

    content = await audio.read()
    with open(input_path, "wb") as f:
        f.write(content)

    output_filename = f"dubbed_{accent}_{file_id}.wav"
    output_path = os.path.join(OUTPUTS_DIR, output_filename)

    strength = max(0.0, min(1.0, float(accent_strength)))
    try:
        print(f"\n[CLONE] Synthesizing [{language} | Accent: {accent} @ {int(strength*100)}%]: '{text[:40]}...'")
    except Exception:
        print(f"\n[CLONE] Synthesizing into [{language}]...")
    t0 = time.time()

    try:
        model = model_container["model"]
        config = model_container["config"]
        device = model_container["device"]
        speakers = model_container.get("speakers", {})

        metrics = extract_voice_metrics(input_path)
        is_female = metrics.get("estimated_pitch_hz", 150) >= 165.0

        anchor_dict = {a["id"]: a for a in ACCENT_ANCHORS}
        anchor_cfg = anchor_dict.get(accent, anchor_dict["us"])
        chosen_speaker = anchor_cfg["female_speaker"] if is_female else anchor_cfg["male_speaker"]

        # Native Accent Decoupling logic
        if accent != "original" and language == "en" and strength > 0.05 and chosen_speaker and chosen_speaker in speakers:
            print(f"[ACCENT CONVERSION] Decoupling Timbre from Accent using anchor '{chosen_speaker}' ({anchor_cfg['name']})...")
            # 1. Extract USER's anatomical voice identity & pitch
            user_voice = model.clone_voice(speaker_wav=input_path, gpt_cond_len=6)
            user_spk_emb = user_voice["speaker_embedding"]
            user_gpt_latents = user_voice["gpt_conditioning_latents"]

            # 2. Extract NATIVE ACCENT anchor prosody latent
            anchor_gpt_latent = speakers[chosen_speaker]["gpt_cond_latent"].to(device)

            # 3. Decouple prosody & accent
            if strength >= 0.95:
                gpt_cond = anchor_gpt_latent
            else:
                T_target = anchor_gpt_latent.shape[1]
                user_aligned = torch.nn.functional.interpolate(
                    user_gpt_latents.transpose(1, 2),
                    size=T_target,
                    mode="linear",
                    align_corners=False
                ).transpose(1, 2)
                gpt_cond = (1.0 - strength) * user_aligned + strength * anchor_gpt_latent

            # 4. Synthesize with User Timbre + Native Pronunciation
            outputs = model.inference(
                text=text,
                language="en",
                gpt_cond_latent=gpt_cond,
                speaker_embedding=user_spk_emb,
                temperature=0.75,
                top_p=0.85
            )
            audio_data = outputs["wav"]
        else:
            # Standard voice cloning
            outputs = model.synthesize(
                text,
                config,
                speaker_wav=input_path,
                gpt_cond_len=3,
                language=language,
            )
            audio_data = outputs["wav"]

        sample_rate = 24000
        sf.write(output_path, audio_data, sample_rate)

        gen_time = round(time.time() - t0, 2)
        duration = round(len(audio_data) / sample_rate, 2)

        return {
            "success": True,
            "audio_url": f"/outputs/{output_filename}",
            "duration": duration,
            "generation_time": gen_time,
            "language": language,
            "accent": accent,
            "accent_name": anchor_cfg["name"],
            "accent_strength": round(strength * 100),
            "text": text,
            "metrics": metrics
        }
    except Exception as e:
        print(f"[CLONE ERROR] {str(e)}")
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
