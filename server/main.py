import os
import torch

# PyTorch 2.6 defaults weights_only=True — GPT-SoVITS checkpoints use HParams, must allow
_orig_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _orig_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

import soundfile as sf
from io import BytesIO
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from gpt_sovits_python import TTS, TTS_Config

app = FastAPI()

# 1. Initialize the Model globally so it loads into VRAM ONCE at boot
sovits_configs = {
    "default": {
        "device": "cuda",
        "is_half": False,
        "t2s_weights_path": "/weights/s1bert25hz-2kh-longer-epoch=68e-step=50232.ckpt",
        "vits_weights_path": "/weights/s2G488k.pth",
        "cnhuhbert_base_path": "/weights/english-hubert-base",
        "bert_base_path": "/weights/english-bert-base-uncased"
    }
}

print("[System] Loading GPT-SoVITS models into VRAM...")
tts_pipeline = TTS(TTS_Config(sovits_configs))

class TTSRequest(BaseModel):
    text: str
    pattern: str

PROFILES_DIR = "/voice_module/voice_profiles"

@app.post("/synthesize")
async def synthesize_speech(request: TTSRequest):
    wav_path = os.path.join(PROFILES_DIR, f"{request.pattern}.wav")
    txt_path = os.path.join(PROFILES_DIR, f"{request.pattern}.txt")

    if not os.path.exists(wav_path) or not os.path.exists(txt_path):
        raise HTTPException(status_code=400, detail="Voice pattern not found.")

    with open(txt_path, "r", encoding="utf-8") as f:
        ref_text = f.read().strip()

    # 2. The Actual Inference Engine Block
    params = {
        "text": request.text,
        "text_lang": "en",
        "ref_audio_path": wav_path,
        "prompt_text": ref_text,
        "prompt_lang": "en",
        "media_type": "wav"
    }

    try:
        # GPT-SoVITS returns a generator yielding the sample rate and audio array
        generator = tts_pipeline.run(params)
        sr, audio_data = next(generator)
        print(f"[DEBUG] sr={sr}, audio shape={audio_data.shape}, dtype={audio_data.dtype}, duration={len(audio_data)/sr:.2f}s")
        wav_io = BytesIO()
        sf.write(wav_io, audio_data, sr, format='WAV')

        # Convert the raw array into a WAV byte stream in memory
        wav_io = BytesIO()
        sf.write(wav_io, audio_data, sr, format='WAV')
        wav_io.seek(0)

        return StreamingResponse(wav_io, media_type="audio/wav")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
