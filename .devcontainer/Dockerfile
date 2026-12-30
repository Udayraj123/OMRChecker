ARG UV_VERSION=latest
# Base image Python for the IDE; project requires-python >=3.14 and `uv sync`
# installs that interpreter into UV_PROJECT_ENVIRONMENT.
ARG PYTHON_VERSION=3.13-bookworm


FROM ghcr.io/astral-sh/uv:$UV_VERSION AS uv


FROM mcr.microsoft.com/devcontainers/python:1-$PYTHON_VERSION
LABEL maintainer="Udayraj123 <16881051+Udayraj123@users.noreply.github.com>"

# The base image's Yarn apt source has an expired signing key and breaks apt-get update
# hadolint ignore=DL3008
RUN export DEBIAN_FRONTEND=noninteractive \
    && rm -f /etc/apt/sources.list.d/yarn.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
    # OpenCV runtime
    libgl1 libglib2.0-0 \
    # QR / barcode fields (pyzbar)
    libzbar0 \
    # Building wheels without binaries
    gcc \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv --chown=vscode /uv /uvx /bin/
