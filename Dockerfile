FROM ubuntu:24.04

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    build-essential \
    git \
    libgl1 \
    libglib2.0-0t64 \
    libsm6 \
    libice6 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

COPY requirements.txt requirements.laptop.lock.txt /tmp/

RUN python -m pip install --no-cache-dir \
    torch==2.11.0+cu128 \
    torchvision==0.26.0+cu128 \
    --index-url https://download.pytorch.org/whl/cu128 \
    -c /tmp/requirements.laptop.lock.txt

RUN python -m pip install --no-cache-dir \
    -r /tmp/requirements.txt \
    -c /tmp/requirements.laptop.lock.txt

WORKDIR /workspace

CMD ["bash"]