ARG DEBIAN_VERSION=bookworm
ARG UV_VERSION=latest
ARG VARIANT=3.14


FROM ghcr.io/astral-sh/uv:$UV_VERSION AS uv


FROM python:$VARIANT-slim-$DEBIAN_VERSION
LABEL maintainer="Udayraj123 <16881051+Udayraj123@users.noreply.github.com>"

WORKDIR /app

COPY --from=uv /uv /uvx /bin/
COPY pyproject.toml uv.lock ./

ENV PYTHONDONTWRITEBYTECODE=True
ENV PYTHONUNBUFFERED=True
ENV UV_LINK_MODE=copy

# hadolint ignore=DL3008
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    # For OpenCV etc...
    libgl1 libglib2.0-0 \
    # Native runtime used by pyzbar for QR fields
    libzbar0 \
    # For numpy, etc
    gcc \
    # To remove the image size, it is recommended refresh the package cache as follows
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install project dependencies
RUN uv sync --frozen --no-install-project

COPY main.py ./
COPY src ./src

# Headless: OpenCV windows are never opened inside the container
ENV OMR_CHECKER_CONTAINER=True
EXPOSE 8000

# HTTP adapter by default; run the CLI with `docker run <image> uv run main.py -i ...`
CMD ["uv", "run", "--frozen", "--no-sync", "uvicorn", "src.server.app:app", "--host", "0.0.0.0", "--port", "8000"]