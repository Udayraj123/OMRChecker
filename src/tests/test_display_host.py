# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import numpy as np

from src.utils.display_host import (
    NullDisplayHost,
    get_display_host,
    set_display_host,
)
from src.utils.interaction import InteractionUtils
from src.utils.runtime_profile import (
    RuntimeKind,
    capabilities_for,
    use_runtime_capabilities,
)


def test_null_display_host_does_not_retain_image() -> None:
    host = NullDisplayHost()
    image = np.zeros((8, 8), dtype=np.uint8)
    host.show_image("win", image)
    assert host.wait_for_key(1) == -1
    host.close_all_windows()


def test_interaction_show_is_noop_without_gui() -> None:
    set_display_host(NullDisplayHost())
    with use_runtime_capabilities(capabilities_for(RuntimeKind.PYODIDE)):
        InteractionUtils.show("x", np.zeros((4, 4), dtype=np.uint8), pause=0)
    set_display_host(None)


def test_default_host_is_null_under_pyodide_profile() -> None:
    set_display_host(None)
    with use_runtime_capabilities(capabilities_for(RuntimeKind.PYODIDE)):
        host = get_display_host()
        assert isinstance(host, NullDisplayHost)
    set_display_host(None)
