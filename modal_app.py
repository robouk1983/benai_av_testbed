import modal
from fastapi import FastAPI

# Volume with pre-uploaded GPT-SoVITS weights
volume = modal.Volume.from_name("gpt-sovits-weights")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "libsndfile1", "ffmpeg", "cmake", "build-essential",
        "python3-dev", "libgomp1",
    )
    .run_commands(
    "uv pip install --system --no-deps gpt-sovits-python==1.0.0",
)
    .run_commands(
        "uv pip install --system "
        "LangSegment fastapi librosa "
        "numba==0.63.1 llvmlite==0.46.0 'numpy<2' "
        "pytorch-lightning==1.9.5 sentencepiece soundfile transformers uvicorn "
        "ffmpeg-python pyopenjtalk einops cn2an pypinyin jieba-fast g2p-en "
        "'typing_extensions>=4.12.0' "
        "matplotlib"
) 
    .run_commands("python3 -c \"import nltk; nltk.download('averaged_perceptron_tagger_eng')\"")
    
    .add_local_dir(".", remote_path="/root", copy=True)
    .add_local_dir("./voice_module/voice_profiles", remote_path="/voice_module/voice_profiles", copy=True)
    .run_commands("python /root/patch_langsegment.py")
)

app = modal.App("av-testbed-synth-2", image=image)

@app.function(
    gpu="T4",
    volumes={"/weights": volume},
    min_containers=1,
    scaledown_window=300,
)

@modal.asgi_app()
def serve():
    # Import the FastAPI app from server/main.py
    from server.main import app as fastapi_app
    return fastapi_app