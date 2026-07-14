import os
import requests
import wave
import sounddevice as sd
import numpy as np
from io import BytesIO

class BAMVoiceModule:
    def __init__(self, api_url=None):
        if api_url is None:
            api_url = os.getenv('VOICE_ENDPOINT_URL', '')
        self.api_url = f"{api_url}/synthesize"

    def generate_and_play(self, text: str, pattern: str, output_path: str):
        payload = {"text": text, "pattern": pattern}
        print(f"[Voice Module] Dispatching payload using pattern: {pattern}...")
        try:
            response = requests.post(self.api_url, json=payload, timeout=60)
            response.raise_for_status()
            with open(output_path, "wb") as f:
                f.write(response.content)
            self._play_audio(BytesIO(response.content))
        except requests.exceptions.RequestException as exc:
            print(f"[Voice Error] Cloud synthesis failed: {exc}")
            if hasattr(exc, 'response') and exc.response is not None:
                print(f"[Voice Error Detail] {exc.response.text}")

    def _play_audio(self, audio_stream):
        wf = wave.open(audio_stream, 'rb')
        framerate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
        dtype = np.int16 if wf.getsampwidth() == 2 else np.int8
        audio_array = np.frombuffer(frames, dtype=dtype)
        if wf.getnchannels() == 2:
            audio_array = audio_array.reshape(-1, 2)
        sd.play(audio_array, samplerate=framerate)
        sd.wait()

    def close(self):
        pass

if __name__ == "__main__":
    voice = BAMVoiceModule()
    voice.generate_and_play("Perimeter check complete.", "military", "output1.wav")
    voice.generate_and_play("Alright, I've updated the database.", "buddy_buddy", "output2.wav")
    voice.close()
