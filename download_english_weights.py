from huggingface_hub import snapshot_download

# Download the backbone models
# English HuBERT for SoVITS
snapshot_download(repo_id="facebook/hubert-base-ls960", local_dir="./weights/english-hubert-base")
# English BERT for text encoding
snapshot_download(repo_id="bert-base-uncased", local_dir="./weights/english-bert-base-uncased")

# Keep the base SoVITS models if needed, or add logic to download only what's required
print("English backbones downloaded successfully.")
