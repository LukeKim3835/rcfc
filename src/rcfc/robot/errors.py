"""Exceptions raised by robot backends and the safety guard."""

from __future__ import annotations


class RobotError(Exception):
    """Base class for robot errors."""


class NotConnectedError(RobotError):
    """The arm is not connected."""


class RobotFaultError(RobotError):
    """The arm is in FAULT; motion is refused until ``clear_fault()`` is called."""


class RobotBusyError(RobotError):
    """A motion is already in progress; call ``stop()`` first."""


class CommandRejectedError(RobotError):
    """A command failed validation. ``reasons`` lists every violated rule."""

    def __init__(self, reasons: list[str]) -> None:
        self.reasons = tuple(reasons)
        super().__init__("command rejected: " + "; ".join(reasons))


class WaitTimeoutError(RobotError):
    """``wait_until_idle`` timed out before the motion finished."""
