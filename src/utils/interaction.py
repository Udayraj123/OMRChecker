# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import cv2

from src.utils.constants import WAIT_KEYS
from src.utils.display_host import (
    close_all_on_wait_key,
    get_display_host,
    get_screen_host,
)
from src.utils.drawing import DrawingUtils
from src.utils.image import ImageUtils
from src.utils.logger import logger
from src.utils.runtime_profile import get_runtime_capabilities, require_capability


class ImageMetrics:
    # TODO: fix window metrics doesn't account for the doc/taskbar on macos
    def __init__(self) -> None:
        width, height = get_screen_host().get_primary_size()
        self.window_width = width
        self.window_height = height
        self.window_x = 0
        self.window_y = 0

    def update_from_screen(self) -> None:
        width, height = get_screen_host().get_primary_size()
        self.window_width = width
        self.window_height = height

    def set_window_pos(self, pos) -> None:
        self.window_x, self.window_y = pos

    def update_for_shape(self, h, w) -> None:
        # TODO: get ppi for correct positioning?
        adjustment_ratio = 3
        h, w = h // adjustment_ratio, w // adjustment_ratio
        if self.window_x + w > self.window_width:
            self.window_x = 0
            if self.window_y + h > self.window_height:
                self.window_y = 0
            else:
                self.window_y += h
        else:
            self.window_x += w


class SelectROI:
    draw_color = (255, 0, 0)

    def __init__(self) -> None:
        # Our ROI, defined by two points
        self.rectangle_tl, self.rectangle_br = (0, 0), (0, 0)
        # True while ROI is actively being drawn by mouse
        self.drawing = False
        # True while ROI is drawn but is pending use or cancel
        self.show_drawing = False

    def on_mouse(self, event, x, y, _flags, _userdata) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            # Left click down (select first point)
            self.drawing = self.show_drawing = True
            self.rectangle_tl = self.rectangle_br = x, y
        elif event == cv2.EVENT_MOUSEMOVE:
            # Drag to second point
            if self.drawing:
                self.rectangle_br = x, y
        elif event == cv2.EVENT_LBUTTONUP:
            # Left click up (select second point)
            self.drawing = False
            self.rectangle_br = x, y

    def run_selector_gui(self, name, image_to_show) -> None:
        host = get_display_host()
        # Make a copy for drawing ROIs
        image_copy = image_to_show.copy()
        host.show_image(name, image_copy)

        while True:
            if self.drawing:
                # Reset to source image
                image_copy = image_to_show.copy()
                tl = self.rectangle_tl

                # TODO: debug the GUI lag here -
                """
                tl, br = self.rectangle_tl, self.rectangle_br
                if tl != br:
                    tl, br = ImageUtils.clip_zone_to_image_bounds([tl, br], image_copy)
                    # Re-draw the rectangle
                    cv2.rectangle(image_copy, tl, br, SelectROI.draw_color, 2)
                """

                DrawingUtils.draw_symbol(image_copy, "x", tl, tl)
                DrawingUtils.draw_text(image_copy, str(tl), tl)

                host.show_image(name, image_copy)

            pressed = host.wait_for_key(1)
            if pressed in {WAIT_KEYS.ENTER, WAIT_KEYS.SPACE}:
                # Pressed Enter or Space to use ROI
                self.drawing = False
                self.show_drawing = False
                # here do something with ROI points values (rectangle_tl and rectangle_br)
            elif pressed in {ord("c"), ord("C"), WAIT_KEYS.ESCAPE}:
                # Pressed C or Esc to cancel ROI
                self.drawing = False
                self.show_drawing = False
            elif pressed in {ord("q"), ord("Q")}:
                # Pressed Q to exit
                break

    def show(self, name, image_to_show) -> None:
        require_capability("supports_set_layout_roi", feature="setLayout ROI editor")
        host = get_display_host()
        # Enable status bar in the named window window
        host.create_named_window(name, cv2.WINDOW_GUI_EXPANDED)

        # Register the mouse callback
        host.set_mouse_callback(name, self.on_mouse)

        # Run the GUI
        self.run_selector_gui(name, image_to_show)


class InteractionUtils:
    """Perform primary functions such as displaying images and reading responses."""

    image_metrics = ImageMetrics()

    select_roi = SelectROI()

    @staticmethod
    def show(  # noqa: PLR0913
        name,
        image,
        pause=1,
        resize_to_width=False,
        resize_to_height=False,
        reset_pos=None,
        config=None,
    ) -> None:
        if not get_runtime_capabilities().supports_gui_windows:
            return
        host = get_display_host()
        image_metrics = InteractionUtils.image_metrics
        if image is None:
            logger.warning(f"'{name}' - NoneType image to show!")
            if pause:
                host.close_all_windows()
            return
        if config is not None:
            display_width, display_height = config.outputs.display_image_dimensions
            if resize_to_width:
                image_to_show = ImageUtils.resize_single(image, u_width=display_width)
            elif resize_to_height:
                image_to_show = ImageUtils.resize_single(image, u_height=display_height)
            else:
                image_to_show = image
        else:
            image_to_show = image

        if not host.is_window_open(name):
            host.create_named_window(name)

        # Show the image in the named window (caller owns the Mat; host must not retain it)
        host.show_image(name, image_to_show)

        if reset_pos:
            image_metrics.set_window_pos(reset_pos)

        host.move_named_window(
            name,
            image_metrics.window_x,
            image_metrics.window_y,
        )

        h, w = image_to_show.shape[:2]

        # Set next window position
        margin = 25
        h += margin
        w += margin

        image_metrics.update_for_shape(h, w)

        if pause:
            logger.info(
                f"Showing '{name}'\n\t Press Q on image to continue. Press Ctrl + C in terminal to exit"
            )

            close_all_on_wait_key("q")
            InteractionUtils.image_metrics.window_x = 0
            InteractionUtils.image_metrics.window_y = 0

    @staticmethod
    def show_for_roi(name, image_to_show) -> None:
        InteractionUtils.select_roi.show(name, image_to_show)
