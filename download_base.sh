#!/bin/sh
set -eu
revision=4036cab694767a299f2b9e6492909664d9414229
url=https://huggingface.co/DeepPavlov/rubert-base-cased/resolve/$revision
mkdir -p artifacts/rubert-base
for name in config.json tokenizer_config.json special_tokens_map.json vocab.txt pytorch_model.bin
do
    path="artifacts/rubert-base/$name"
    curl -fsSL --retry 2 --max-time 240 "$url/$name" -o "$path.part"
    mv "$path.part" "$path"
done
shasum -a 256 -c base.sha256
