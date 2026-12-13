#!/bin/sh
# Только публичные данные модели. Не требует аккаунта или токена.
set -eu
revision=e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae
url=https://huggingface.co/cointegrated/rubert-tiny2/resolve/$revision
mkdir -p artifacts/rubert-tiny2
for name in config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors
do
    path="artifacts/rubert-tiny2/$name"
    curl -fsSL --retry 2 "$url/$name" -o "$path.part"
    mv "$path.part" "$path"
done
shasum -a 256 -c model.sha256
