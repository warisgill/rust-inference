FROM mcr.microsoft.com/devcontainers/base:ubuntu-24.04

RUN apt-get update && export DEBIAN_FRONTEND=noninteractive \
    && apt-get install -y --no-install-recommends \
        build-essential \
        pkg-config \
        libssl-dev \
        cmake \
        clang \
        libclang-dev \
        lld \
        tmux \
        jq \
        fish \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb -o /tmp/cuda-keyring.deb \
    && dpkg -i /tmp/cuda-keyring.deb \
    && rm -f /tmp/cuda-keyring.deb \
    && apt-get update && export DEBIAN_FRONTEND=noninteractive \
    && apt-get install -y --no-install-recommends \
        cuda-toolkit-13-0 \
    && rm -rf /var/lib/apt/lists/*

ENV CUDA_HOME=/usr/local/cuda
ENV PATH="${CUDA_HOME}/bin:${PATH}"
ENV LD_LIBRARY_PATH="${CUDA_HOME}/lib64"

RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

USER vscode

RUN curl -fsSL https://claude.ai/install.sh | bash \
    && curl -fsSL https://gh.io/copilot-install | bash \
    && curl -fsSL https://herdr.dev/install.sh | sh

RUN echo 'eval "$(starship init bash)"' >> ~/.bashrc \
    && mkdir -p ~/.config/fish \
    && printf 'fish_add_path ~/.local/bin\nstarship init fish | source\n' >> ~/.config/fish/config.fish \
    && curl -fsSL https://starship.rs/presets/toml/pastel-powerline.toml -o ~/.config/starship.toml
