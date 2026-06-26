from huggingface_hub import snapshot_download
snapshot_download(repo_id="lj1995/GPT-SoVITS", local_dir="./weights")
print("Done.")