FROM debian:bookworm-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl cmake ninja-build g++ pkg-config && rm -rf /var/lib/apt/lists/*
ARG REV=779b413a673d8c05b3be7c7108bf5d5e45841f9b
WORKDIR /src
RUN curl -fsSL --retry 3 https://codeload.github.com/ggml-org/llama.cpp/tar.gz/${REV} | tar xz --strip-components=1
RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF && cmake --build build --target llama-server -j 4

FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* && pip install --no-cache-dir huggingface-hub
COPY --from=build /src/build/bin/ /opt/llama/
ENV LD_LIBRARY_PATH=/opt/llama PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/home/user
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app
COPY --chown=user live/server.py live/app.html ./
COPY --chown=user examples/ask_controller.py examples/
COPY --chown=user experiments/llama-harness/machine.py experiments/llama-harness/
COPY --chown=user fiw/__init__.py fiw/asm.py fiw/spec.py fiw/ref.py fiw/oracle.py fiw/
CMD ["python", "server.py"]
