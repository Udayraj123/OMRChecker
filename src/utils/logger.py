# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import logging
from typing import TYPE_CHECKING

from rich.console import Console
from rich.logging import RichHandler

if TYPE_CHECKING:
    from collections.abc import Callable

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True)],
)

DEFAULT_LOG_LEVEL_MAP = {
    "critical": True,
    "error": True,
    "warning": True,
    "info": True,
    "debug": True,
}


# Decorator to stringify the message
def stringify(func: Callable) -> Callable:
    def inner(self, level_name: str, *msg: object, sep=" ") -> None:
        string_messages = []
        for part in msg:
            if not isinstance(part, str):
                string_messages.append(str(part))
            else:
                string_messages.append(part)

        return func(self, level_name, *string_messages, sep=sep)

    return inner


class Logger:
    def __init__(self, name) -> None:
        self.log = logging.getLogger(name)
        self.log.setLevel(logging.DEBUG)
        self.reset_log_levels()

    def set_log_levels(self, show_logs_by_type) -> None:
        self.show_logs_by_type = {**DEFAULT_LOG_LEVEL_MAP, **show_logs_by_type}

    def reset_log_levels(self) -> None:
        self.show_logs_by_type = DEFAULT_LOG_LEVEL_MAP

    def debug(self, *msg: object, sep=" ") -> None:
        return self.logutil("debug", *msg, sep=sep)

    def info(self, *msg: object, sep=" ") -> None:
        return self.logutil("info", *msg, sep=sep)

    def warning(self, *msg: object, sep=" ") -> None:
        return self.logutil("warning", *msg, sep=sep)

    def error(self, *msg: object, sep=" ") -> None:
        return self.logutil("error", *msg, sep=sep)

    def critical(self, *msg: object, sep=" ") -> None:
        return self.logutil("critical", *msg, sep=sep)

    # set stack level to 3 so that the caller of this function is logged, not this function itself.
    # stack-frame - self.log.debug - logutil - stringify - log method - caller
    @stringify
    def logutil(self, level_name: str, *msg: object, sep=" ") -> None:
        if self.show_logs_by_type[level_name] is False:
            return None
        log_method = getattr(self.log, level_name, None)
        if not log_method:
            error_message = f"Logger has no method {level_name}"
            raise AttributeError(error_message)
        return log_method(sep.join(map(str, msg)), stacklevel=4)


logger = Logger(__name__)
console = Console()
