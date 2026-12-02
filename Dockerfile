# syntax=docker/dockerfile:1

FROM debian:trixie-slim AS sdcpp-builder

# Verified commit newer than 0a7ae07 (master-584-0a7ae07) fixing CVE-2026-47748 & CVE-2026-47749
ARG SD_CPP_COMMIT=75b3b99053bd43c93fedd9077159c1d530a5bd4c
# Supported backends: cpu (default), cuda (requires CUDA toolkit base image), vulkan
ARG SD_BACKEND=cpu

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    git \
    && if [ "${SD_BACKEND}" = "vulkan" ]; then apt-get install -y --no-install-recommends glslc libvulkan-dev; fi \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git init stable-diffusion.cpp \
    && cd stable-diffusion.cpp \
    && git remote add origin https://github.com/leejet/stable-diffusion.cpp.git \
    && git fetch --depth 1 origin "${SD_CPP_COMMIT}" \
    && git checkout FETCH_HEAD \
    && git submodule update --init --recursive --depth 1

WORKDIR /src/stable-diffusion.cpp
RUN CMAKE_FLAGS="-DCMAKE_BUILD_TYPE=Release -DSD_BUILD_SHARED_LIBS=OFF" \
    && if [ "${SD_BACKEND}" = "cuda" ]; then CMAKE_FLAGS="${CMAKE_FLAGS} -DSD_CUDA=ON"; fi \
    && if [ "${SD_BACKEND}" = "vulkan" ]; then CMAKE_FLAGS="${CMAKE_FLAGS} -DSD_VULKAN=ON"; fi \
    && cmake -B build ${CMAKE_FLAGS} \
    && cmake --build build --target sd-cli -j"$(nproc)"


FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.12 /uv /usr/local/bin/uv
COPY --from=sdcpp-builder /src/stable-diffusion.cpp/build/bin/sd-cli /usr/local/bin/sd-cli
RUN ln -sf /usr/local/bin/sd-cli /usr/local/bin/sd

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/MoneyPrinterTurbo" \
    HOME=/home/appuser \
    XDG_CACHE_HOME=/home/appuser/.cache \
    HF_HOME=/home/appuser/.cache/huggingface \
    TORCH_HOME=/home/appuser/.cache/torch \
    MPLCONFIGDIR=/tmp/matplotlib \
    STREAMLIT_CONFIG_DIR=/tmp/streamlit \
    SD_CLI_BIN=/usr/local/bin/sd-cli \
    SD_MODELS_DIR=/MoneyPrinterTurbo/models

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    espeak-ng \
    ffmpeg \
    fonts-dejavu-core \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -g 1000 appuser \
    && useradd -m -u 1000 -g 1000 -s /usr/sbin/nologin appuser \
    && mkdir -p /MoneyPrinterTurbo /MoneyPrinterTurbo/storage /MoneyPrinterTurbo/state /MoneyPrinterTurbo/models /MoneyPrinterTurbo/assets/sfx /home/appuser/.cache \
    && chown -R 1000:1000 /MoneyPrinterTurbo /home/appuser

WORKDIR /MoneyPrinterTurbo

# CPU-only PyTorch first to avoid unused CUDA libraries in default container.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt requirements-security.txt ./
RUN uv pip install --system --no-cache --overrides requirements-security.txt -r requirements.txt pytest==9.1.1 \
    && python -m spacy download en_core_web_sm

COPY --chown=1000:1000 . /MoneyPrinterTurbo

RUN cp -n /MoneyPrinterTurbo/config.example.toml /MoneyPrinterTurbo/config.toml \
    && chown -R 1000:1000 /MoneyPrinterTurbo

USER 1000:1000

EXPOSE 8501 8080 8081

CMD ["streamlit", "run", "./webui/Main.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.serverAddress=127.0.0.1", "--server.enableCORS=True", "--browser.gatherUsageStats=False", "--client.toolbarMode=minimal", "--logger.hideWelcomeMessage=True", "--server.showEmailPrompt=False"]
