import sys; from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], local_dir="corpora/models/" + sys.argv[1].split("/")[1], allow_patterns=["*.json", "model.safetensors", "*.txt", "*.model"]))
