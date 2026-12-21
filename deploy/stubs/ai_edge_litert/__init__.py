"""Stub: ai_edge_litert not available (no Edge TPU hardware).

Frigate imports from ai_edge_litert.interpreter at module import time
even when bird recognition is not configured.  Provide a no-op stub so
the import succeeds and Frigate can start.
"""


class Interpreter:
    """Stub interpreter class - not functional without Edge TPU."""

    def __init__(self, *args, **kwargs):
        pass


def load_delegate(*args, **kwargs):
    """Stub delegate loader - returns None."""
    return None


load_with_delegate = load_delegate
