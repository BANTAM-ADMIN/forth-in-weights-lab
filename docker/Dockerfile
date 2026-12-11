FROM python:3.12-slim-bookworm
# gforth and libtool are for building hexaforth's own kernel image: its
# cross-compiler is Forth, and calls C through gforth's C interface.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev make \
        gforth libtool libtool-bin libltdl-dev libffi-dev \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy pytest
# PyTorch with CUDA: for training small models beside the machine (fiw/reflex.py)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu124
# transformers: to run a small pretrained language model beside the organ (fiw/lm.py)
RUN pip install --no-cache-dir transformers safetensors
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/work HOME=/tmp
WORKDIR /work
