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
    "pytorch-lightning==1.9.5 sentencepiece soundfile "
    "'transformers==4.36.2' 'huggingface_hub<0.20' uvicorn "
    "ffmpeg-python pyopenjtalk einops cn2an pypinyin jieba-fast g2p-en "
    "'typing_extensions>=4.12.0' "
    "matplotlib setuptools"
)

    .run_commands("python3 -c \"import nltk; nltk.download('averaged_perceptron_tagger_eng')\"")

    .add_local_dir(".", remote_path="/root", copy=True)
    .add_local_dir("./voice_module/voice_profiles", remote_path="/voice_module/voice_profiles", copy=True)
    .run_commands("python /root/patch_langsegment.py")
)

app = modal.App("av-testbed-synth-4", image=image)

@app.function(
    volumes={"/weights": volume},
    timeout=1800,
)
def download_weights():
    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id="facebook/hubert-base-ls960",
        local_dir="/weights/english-hubert-base",
        local_dir_use_symlinks=False,
    )
    snapshot_download(
        repo_id="bert-base-uncased",
        local_dir="/weights/english-bert-base-uncased",
        local_dir_use_symlinks=False,
    )
    volume.commit()
    print("Done — real files in volume.")

@app.function(
    gpu="T4",
    volumes={"/weights": volume},
    min_containers=0,
    scaledown_window=600,
)

@modal.asgi_app()
def serve():
    # Import the FastAPI app from server/main.py
    from server.main import app as fastapi_app
    return fastapi_app