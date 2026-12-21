"""Stub interpreter module for ai_edge_litert.

Frigate imports from ai_edge_litert.interpreter at module import time.
Provides a no-op Interpreter class and load_delegate function so the
import succeeds and Frigate can start.
"""


class Interpreter:
    """Stub interpreter class - not functional without Edge TPU."""

    def __init__(self, *args, **kwargs):
        pass


def load_delegate(*args, **kwargs):
    """Stub delegate loader - returns None."""
    return None


load_with_delegate = load_delegate
