# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Resolve checkpoint paths and cache loaded torch models by absolute path."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.utils.exceptions import InputConfigurationError

if TYPE_CHECKING:
    from collections.abc import Callable

_MODEL_CACHE: dict[str, tuple[Any, dict[str, Any]]] = {}


def resolve_weights_path(
    weights_text: str,
    *,
    config_path: str | Path | None,
    setting_name: str,
) -> Path:
    """Resolve relative weights against the config directory (else cwd)."""
    stripped = str(weights_text or "").strip()
    if not stripped:
        msg = f"{setting_name} is required when the feature is enabled"
        raise InputConfigurationError(msg)
    weights_path = Path(stripped)
    if not weights_path.is_absolute():
        if config_path not in (None, "config.json"):
            weights_path = Path(config_path).resolve().parent / weights_path
        else:
            weights_path = Path.cwd() / weights_path
    if not weights_path.is_file():
        msg = f"{setting_name} not found: {weights_path}"
        raise InputConfigurationError(msg)
    return weights_path


def load_cached_weights[T](
    weights_path: Path,
    loader: Callable[[Path], tuple[T, dict[str, Any]]],
    *,
    import_error_message: str,
) -> tuple[T, dict[str, Any]]:
    cache_key = str(weights_path.resolve())
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    try:
        model, metadata = loader(weights_path)
    except ImportError as error:
        raise InputConfigurationError(import_error_message) from error
    _MODEL_CACHE[cache_key] = (model, metadata)
    return model, metadata


def clear_weights_cache() -> None:
    _MODEL_CACHE.clear()
