from email.mime import text
import os
import re
import json
import queue
import sys
import threading
from colorlog import root
import requests
import numpy as np
import sounddevice as sd
import soundfile as sf
from faster_whisper import WhisperModel
import torch
from kokoro_onnx import Kokoro
import tkinter as tk
from tkinter import ttk, scrolledtext
from voice_module.tts_client import BAMVoiceModule

# Load the environment variables from your local .env file securely
from dotenv import load_dotenv
load_dotenv()

# Extract configurations dynamically out of the environment state
VOICE_ENDPOINT_URL = os.getenv("VOICE_ENDPOINT_URL", "https://your-serverless-gpu-endpoint.modal.run")
ENABLE_CLOUD_VOICE = os.getenv("ENABLE_CLOUD_VOICE", "true").lower() == "true"
LLM_MODE = os.getenv("LLM_MODE", "OPENROUTER")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "qwen/qwen-2.5-7b-instruct")
LOCAL_OLLAMA_MODEL = os.getenv("LOCAL_OLLAMA_MODEL", "qwen2.5:3b-instruct")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

SAMPLE_RATE = 16000
VAD_SILENCE_LIMIT = 15

# Safety guard check before firing up the engines
if LLM_MODE == "OPENROUTER" and not OPENROUTER_API_KEY:
    print("ERROR: LLM_MODE is set to 'OPENROUTER' but 'OPENROUTER_API_KEY' is missing in your .env file.")
    sys.exit(1)

gui_queue = queue.Queue()
audio_level_queue = queue.Queue()

# =====================================================================
# BACKGROUND MULTI-THREADED MODEL PROCESSING LAYER
# =====================================================================
class VoiceWorkerThread(threading.Thread):
    def __init__(self):
        super().__init__()
        self.daemon = True
        self.running = True
        self.asr_model = None
        self.tts_model = None
        self.current_profile = "service_support"
        self.cloud_voice = BAMVoiceModule(VOICE_ENDPOINT_URL) if ENABLE_CLOUD_VOICE else None

    def set_profile(self, profile):
        self.current_profile = profile

    def run(self):
        # Initialize models on a background thread so the desktop UI window stays responsive
        self.update_status("INITIALIZING CORE MODELS", "#eab308")
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.asr_model = WhisperModel("base.en", device=device, compute_type="int8")
        
        if not os.path.exists("kokoro-v1.0.int8.onnx") or not os.path.exists("voices-v1.0.bin"):
            self.update_status("ERROR: MISSING ONNX FILES", "#ef4444")
            return
        self.tts_model = Kokoro("kokoro-v1.0.int8.onnx", "voices-v1.0.bin")
        
        while self.running:
            self.update_status(f"IDLE / LISTENING ({LLM_MODE} MODE)", "#22c55e")
            recorded_path = self.capture_microphone_stream()
            
            if not self.running or recorded_path == "empty.wav": continue
            
            self.update_status("LOCAL ASR TRANSCRIPTION", "#a855f7")
            segments, _ = self.asr_model.transcribe(recorded_path, beam_size=3)
            user_text = " ".join([seg.text for seg in segments]).strip()
            
            if not user_text: continue
                
            gui_queue.put({"type": "user_text", "content": user_text})
            
            # Choose the processing path based on your .env switch
            if LLM_MODE == "OPENROUTER":
                self.update_status("CLOUD OPENROUTER ROUTING", "#0284c7")
                self.query_openrouter_stream(user_text)
            else:
                self.update_status("LOCAL OLLAMA INFERENCE", "#f97316")
                self.query_local_ollama_stream(user_text)

    def update_status(self, text, color):
        gui_queue.put({"type": "status", "text": text, "color": color})

    def capture_microphone_stream(self):
        audio_buffer = []
        silent_frame_count = 0
        has_detected_speech = False
        input_queue = queue.Queue()
        
        def callback(indata, frames, time, status):
            input_queue.put(indata.copy())

        stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32', callback=callback)
        with stream:
            while self.running:
                try:
                    audio_frame = input_queue.get(timeout=0.1)
                    audio_buffer.append(audio_frame)
                    rms_amplitude = np.sqrt(np.mean(audio_frame**2))
                    audio_level_queue.put(rms_amplitude)
                    
                    if rms_amplitude > 0.015:
                        has_detected_speech = True
                        silent_frame_count = 0
                    elif has_detected_speech:
                        silent_frame_count += 1
                    
                    if has_detected_speech and silent_frame_count > VAD_SILENCE_LIMIT:
                        break
                except queue.Empty:
                    if has_detected_speech: break
                        
        if len(audio_buffer) == 0: return "empty.wav"
        compiled_audio = np.concatenate(audio_buffer, axis=0)
        temp_filepath = "dual_input_buffer.wav"
        sf.write(temp_filepath, compiled_audio, SAMPLE_RATE)
        return temp_filepath

    def query_openrouter_stream(self, user_prompt):
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}", "Content-Type": "application/json", "X-Title": "BAM Dual Plan"}
        payload = {
            "model": OPENROUTER_MODEL,
            "messages": [{"role": "user", "content": f"Keep your response short and conversational. Prompt: {user_prompt}"}],
            "stream": True
        }
        try:
            response = requests.post(url, headers=headers, data=json.dumps(payload), stream=True)
            self.orchestrate_audio_playback_loop(response, mode="openrouter")
        except Exception as e:
            gui_queue.put({"type": "agent_token", "content": f"\n[Cloud Connection Error]: {e}"})

    def query_local_ollama_stream(self, user_prompt):
        # Uses the OLLAMA_HOST address pulled cleanly from your .env file
        url = f"{OLLAMA_HOST}/api/generate"
        payload = {
            "model": LOCAL_OLLAMA_MODEL,
            "prompt": f"You are a local engineering voice substrate. Keep your response short and direct. Prompt: {user_prompt}",
            "stream": True,
            "options": {"num_ctx": 2048}
        }
        try:
            response = requests.post(url, json=payload, stream=True)
            self.orchestrate_audio_playback_loop(response, mode="ollama")
        except requests.exceptions.ConnectionError:
            gui_queue.put({"type": "agent_token", "content": f"\n[Ollama Error]: Could not connect to local host. Ensure Ollama is running at {OLLAMA_HOST}."})

    def _get_tts(self, text):
        pattern = self.current_profile
        if self.cloud_voice:
            try:
                self.cloud_voice.generate_and_play(text, pattern, "tts_output.wav")
                return True
            except Exception as e:
                print(f"[Voice Fallback] Cloud error: {e}. Using local Kokoro.")
        
        # Local fallback
        audio_samples, sample_rate = self.tts_model.create(text, voice="af_bella", speed=1.0)
        sd.play(audio_samples, sample_rate)
        sd.wait()
        return True

    def orchestrate_audio_playback_loop(self, response_stream, mode):
        gui_queue.put({"type": "clear_agent"})
        working_text_buffer = ""
        boundary_regex = re.compile(r'(?<=[\.\!\?;\n])\s+')

        for stream_line in response_stream.iter_lines():
            if not self.running: break
            if stream_line:
                try:
                    if mode == "openrouter":
                        if stream_line.startswith(b"data: "):
                            chunk_payload = stream_line[6:]
                            if chunk_payload.strip() == b"[DONE]": break
                            parsed_json = json.loads(chunk_payload.decode('utf-8'))
                            emitted_token = parsed_json['choices'][0]['delta'].get('content', '')
                        else: continue
                    else:
                        parsed_json = json.loads(stream_line.decode('utf-8'))
                        emitted_token = parsed_json.get("response", "")

                    working_text_buffer += emitted_token
                    gui_queue.put({"type": "agent_token", "content": emitted_token})
                    
                    segmented_clauses = boundary_regex.split(working_text_buffer)
                    if len(segmented_clauses) > 1:
                        chunk_ready_for_tts = segmented_clauses[0].strip()
                        working_text_buffer = segmented_clauses[1]
                        
                        if chunk_ready_for_tts:
                            current_status = f"IDLE / LISTENING ({LLM_MODE} MODE)"
                            self.update_status("TTS SPEAKING", "#f43f5e")
                            self._get_tts(chunk_ready_for_tts)
                            self.update_status(current_status, "#22c55e")
                except Exception: continue
                        
        if working_text_buffer.strip() and self.running:
            self.update_status("TTS SPEAKING", "#f43f5e")
            self._get_tts(working_text_buffer.strip())

# =====================================================================
# 3. INTERFACE COMPONENT LAYER (GUI NATIVE CONTAINER)
# =====================================================================
class VoiceAppGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("BAM Infrastructure: Multi-Lane Real-Time Testbed")
        self.root.geometry("600x520")
        self.root.configure(bg="#0f172a")
        
        self.status_card = tk.Label(root, text="SYSTEM STANDBY", font=("Arial", 11, "bold"), bg="#1e293b", fg="#ffffff", height=2)
        self.status_card.pack(fill=tk.X, padx=15, pady=10)
        
        meter_frame = tk.Frame(root, bg="#1e293b", bd=1, relief=tk.SOLID)
        meter_frame.pack(fill=tk.X, padx=15, pady=5)
        tk.Label(meter_frame, text="MIC ACTIVITY METER:", font=("Arial", 8, "bold"), bg="#1e293b", fg="#94a3b8").pack(side=tk.LEFT, padx=10, pady=8)
        
        self.vu_canvas = tk.Canvas(meter_frame, width=400, height=14, bg="#0f172a", highlightthickness=0)
        self.vu_canvas.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        self.vu_bar = self.vu_canvas.create_rectangle(0, 0, 0, 14, fill="#22c55e")
        
        tk.Label(root, text="LAST TRANSCRIBED USER INPUT:", font=("Arial", 9, "bold"), bg="#0f172a", fg="#38bdf8").pack(anchor=tk.W, padx=15, pady=5)
        self.user_display = tk.Text(root, height=2, bg="#1e293b", fg="#f8fafc", font=("Courier", 10), bd=0, padx=10, pady=5)
        self.user_display.pack(fill=tk.X, padx=15, pady=5)
        
        tk.Label(root, text=f"LIVE RESPONSE STREAM:", font=("Arial", 9, "bold"), bg="#0f172a", fg="#38bdf8").pack(anchor=tk.W, padx=15, pady=5)
        self.agent_display = scrolledtext.ScrolledText(root, height=10, bg="#1e293b", fg="#cbd5e1", font=("Arial", 10), bd=0, padx=10, pady=10)
        self.agent_display.pack(fill=tk.BOTH, expand=True, padx=15, pady=5)
        
        # Profile selector
        tk.Label(root, text="VOICE PROFILE:", font=("Arial", 9, "bold"), bg="#0f172a", fg="#38bdf8").pack(anchor=tk.W, padx=15, pady=(10,0))
        self.profile_combo = ttk.Combobox(root, values=["service_support", "buddy_buddy", "military"], state="readonly")
        self.profile_combo.set("service_support")
        self.profile_combo.pack(fill=tk.X, padx=15, pady=5)
        self.profile_combo.bind("<<ComboboxSelected>>", self._on_profile_change)

        # TTS direct test panel
        tk.Label(root, text="DIRECT TTS TEST:", font=("Arial", 9, "bold"), bg="#0f172a", fg="#38bdf8").pack(anchor=tk.W, padx=15, pady=(10,0))
        tts_frame = tk.Frame(root, bg="#0f172a")
        tts_frame.pack(fill=tk.X, padx=15, pady=5)
        self.tts_test_entry = tk.Entry(tts_frame, bg="#1e293b", fg="#f8fafc", font=("Courier", 10), insertbackground="#f8fafc")
        self.tts_test_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.tts_test_entry.insert(0, "Type text to test synthesis here")
        tk.Button(tts_frame, text="Test TTS", command=self._fire_tts_test, bg="#0284c7", fg="#ffffff", font=("Arial", 9, "bold"), relief=tk.FLAT, padx=10).pack(side=tk.RIGHT)

        self.worker = VoiceWorkerThread()
        self.worker.start()
        self.update_gui_loop()
        self.update_vu_loop()

    def update_gui_loop(self):
        try:
            while True:
                task_frame = gui_queue.get_nowait()
                f_type = task_frame.get("type")
                if f_type == "status":
                    self.status_card.configure(text=task_frame["text"], bg=task_frame["color"])
                elif f_type == "user_text":
                    self.user_display.delete("1.0", tk.END)
                    self.user_display.insert(tk.END, task_frame["content"])
                elif f_type == "clear_agent":
                    self.agent_display.delete("1.0", tk.END)
                elif f_type == "agent_token":
                    self.agent_display.insert(tk.END, task_frame["content"])
                    self.agent_display.see(tk.END)
                gui_queue.task_done()
        except queue.Empty: pass
        self.root.after(30, self.update_gui_loop)

    def update_vu_loop(self):
        try:
            current_amplitude = 0
            while True:
                current_amplitude = audio_level_queue.get_nowait()
                audio_level_queue.task_done()
        except queue.Empty: pass
        normalized_width = min(int(current_amplitude * 2500), 400)
        self.vu_canvas.coords(self.vu_bar, 0, 0, normalized_width, 14)
        if normalized_width > 320: self.vu_canvas.itemconfig(self.vu_bar, fill="#ef4444")
        elif normalized_width > 100: self.vu_canvas.itemconfig(self.vu_bar, fill="#eab308")
        else: self.vu_canvas.itemconfig(self.vu_bar, fill="#22c55e")
        self.root.after(15, self.update_vu_loop)

    def _on_profile_change(self, event):
        selected = self.profile_combo.get()
        self.worker.set_profile(selected)
        
    def _fire_tts_test(self):
        text = self.tts_test_entry.get().strip()
        if not text or text == "Type text to test synthesis here":
            return
        def _run():
            self.worker.update_status("TTS TEST SPEAKING", "#f43f5e")
            self.worker._get_tts(text)
            self.worker.update_status("TTS TEST DONE", "#22c55e")
        threading.Thread(target=_run, daemon=True).start()
        
    def close_app(self):
        self.worker.running = False
        sd.stop()
        self.root.destroy()

if __name__ == "__main__":
    window = tk.Tk()
    app = VoiceAppGUI(window)
    window.protocol("WM_DELETE_WINDOW", app.close_app)
    window.mainloop()