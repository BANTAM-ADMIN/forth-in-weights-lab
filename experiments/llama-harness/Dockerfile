FROM forth-in-weights:1
RUN apt-get update && apt-get install -y --no-install-recommends g++ cmake ninja-build git libssl-dev \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir sentencepiece protobuf pyyaml tqdm requests
