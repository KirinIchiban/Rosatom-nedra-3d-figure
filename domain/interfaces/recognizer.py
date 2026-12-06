from typing import Protocol, Callable
from pathlib import Path

class Recognizer(Protocol):
    def process(self, path: Path, metadata: dict, progress: Callable[[int], None]) -> dict:
        """Return a JSON-compatible ProcessingResult; see CONTRACT.md."""
        ...
