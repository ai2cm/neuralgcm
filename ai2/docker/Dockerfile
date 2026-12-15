# Ai2 fork-only image (never exported upstream). Modelled on ai2cm/ace's
# docker/Dockerfile.
#
# The deps-only target contains every third-party dependency pinned by
# ai2/uv.lock (plus CUDA-enabled jax), but none of neuralgcm or the packages in
# external/. Jobs install those from the git checkout at run time, e.g. with
# gantry:
#   --install "uv pip install --system --no-deps -e external/coordax \
#              -e external/dinosaur -e external/terrax -e external/fesom_jax -e ."
# so the image only needs rebuilding when third-party dependencies change.
#
# Build with `make build_deps_only_image` from the repository root, which
# exports the requirements file this expects in its build context.
FROM python:3.12-slim-bookworm AS deps-only

ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    UV_BREAK_SYSTEM_PACKAGES=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_COMPILE_BYTECODE=1

RUN apt-get update -y && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    git \
    gnupg \
    wget \
    && rm -rf /var/lib/apt/lists/*

# GitHub CLI and yq, as in ace's deps-only image.
RUN curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
    | gpg --dearmor -o /usr/share/keyrings/githubcli-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
    > /etc/apt/sources.list.d/github-cli.list \
    && apt-get update -y && apt-get install -y gh \
    && rm -rf /var/lib/apt/lists/*
RUN wget -q https://github.com/mikefarah/yq/releases/latest/download/yq_linux_amd64 -O /usr/bin/yq \
    && chmod +x /usr/bin/yq

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /usr/local/bin/

COPY requirements.txt /tmp/requirements.txt
RUN uv pip install --no-deps -r /tmp/requirements.txt && rm /tmp/requirements.txt

ENTRYPOINT ["/bin/bash"]
