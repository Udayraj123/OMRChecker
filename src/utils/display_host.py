# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Display and screen hosts for debug windows.

Interaction code talks only to these protocols. Native OpenCV is one
implementation; Null is used in container/Pyodide by default. A future
canvas host can encode a copy and free the Mat without retaining it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
from matplotlib import pyplot as plt

from src.utils.constants import WAIT_KEYS
from src.utils.runtime_profile import get_runtime_capabilities


class DisplayHost(Protocol):
    def show_image(self, name: str, image) -> None: ...

    def wait_for_key(self, delay_ms: int = 1) -> int: ...

    def close_all_windows(self) -> None: ...

    def create_named_window(self, name: str, flags: int | None = None) -> None: ...

    def move_named_window(self, name: str, x: int, y: int) -> None: ...

    def is_window_open(self, name: str) -> bool: ...

    def set_mouse_callback(self, name: str, callback) -> None: ...


class ScreenHost(Protocol):
    def get_primary_size(self) -> tuple[int, int]:
        """Return (width, height) of the primary display."""
        ...


@dataclass
class NullDisplayHost:
    """No-op host: never retains images; safe for headless and Pyodide."""

    def show_image(self, name: str, image) -> None:  # noqa: ARG002
        return None

    def wait_for_key(self, delay_ms: int = 1) -> int:  # noqa: ARG002
        return -1

    def close_all_windows(self) -> None:
        return None

    def create_named_window(self, name: str, flags: int | None = None) -> None:  # noqa: ARG002
        return None

    def move_named_window(self, name: str, x: int, y: int) -> None:  # noqa: ARG002
        return None

    def is_window_open(self, name: str) -> bool:  # noqa: ARG002
        return False

    def set_mouse_callback(self, name: str, callback) -> None:  # noqa: ARG002
        return None


@dataclass(frozen=True)
class FixedScreenHost:
    width: int = 1000
    height: int = 1000

    def get_primary_size(self) -> tuple[int, int]:
        return (self.width, self.height)


class Cv2DisplayHost:
    """OpenCV HighGUI host. Caller keeps Mat ownership; show does not copy."""

    def show_image(self, name: str, image) -> None:
        cv2.imshow(name, image)

    def wait_for_key(self, delay_ms: int = 1) -> int:
        return int(cv2.waitKey(delay_ms))

    def close_all_windows(self) -> None:
        cv2.destroyAllWindows()
        plt.close()

    def create_named_window(self, name: str, flags: int | None = None) -> None:
        if flags is None:
            cv2.namedWindow(name)
        else:
            cv2.namedWindow(name, flags)

    def move_named_window(self, name: str, x: int, y: int) -> None:
        cv2.moveWindow(name, x, y)

    def is_window_open(self, name: str) -> bool:
        try:
            cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            return False
        else:
            return True

    def set_mouse_callback(self, name: str, callback) -> None:
        cv2.setMouseCallback(name, callback)


class ScreeninfoScreenHost:
    def get_primary_size(self) -> tuple[int, int]:
        from screeninfo import ScreenInfoError, get_monitors  # noqa: PLC0415

        try:
            monitor = get_monitors()[0]
        except ScreenInfoError:
            return (1000, 1000)
        except IndexError:
            return (1000, 1000)
        return (int(monitor.width), int(monitor.height))


# Updated from the browser via set_browser_viewport (window.innerWidth/Height).
_browser_viewport: tuple[int, int] = (1000, 1000)


class BrowserViewportScreenHost:
    """Screen size from the browser window; no screeninfo dependency."""

    def get_primary_size(self) -> tuple[int, int]:
        return _browser_viewport


def set_browser_viewport(width: int, height: int) -> None:
    """JS bridge: keep ScreenHost metrics aligned with the page viewport."""
    global _browser_viewport  # noqa: PLW0603
    _browser_viewport = (max(int(width), 1), max(int(height), 1))


_display_host: DisplayHost | None = None
_screen_host: ScreenHost | None = None


def default_display_host() -> DisplayHost:
    if get_runtime_capabilities().supports_gui_windows:
        return Cv2DisplayHost()
    return NullDisplayHost()


def default_screen_host() -> ScreenHost:
    kind = get_runtime_capabilities().kind.value
    if kind == "pyodide":
        return BrowserViewportScreenHost()
    if get_runtime_capabilities().supports_gui_windows:
        return ScreeninfoScreenHost()
    return FixedScreenHost()


def get_display_host() -> DisplayHost:
    global _display_host  # noqa: PLW0603
    if _display_host is None:
        _display_host = default_display_host()
    return _display_host


def get_screen_host() -> ScreenHost:
    global _screen_host  # noqa: PLW0603
    if _screen_host is None:
        _screen_host = default_screen_host()
    return _screen_host


def set_display_host(host: DisplayHost | None) -> None:
    """Inject a host (tests / Pyodide canvas). None restores lazy default."""
    global _display_host  # noqa: PLW0603
    _display_host = host


def set_screen_host(host: ScreenHost | None) -> None:
    global _screen_host  # noqa: PLW0603
    _screen_host = host


def close_all_on_wait_key(key: str = "q") -> None:
    host = get_display_host()
    while host.wait_for_key(1) & 0xFF not in {ord(key), WAIT_KEYS.ESCAPE}:
        pass
    host.close_all_windows()
