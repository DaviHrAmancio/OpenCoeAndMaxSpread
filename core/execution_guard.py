"""Guardas leves de execução e contadores de diagnóstico.

O objetivo é detectar regressões de pipeline duplicado sem acoplar o motor
quantitativo à interface gráfica. Os contadores vivem apenas no processo atual,
portanto reiniciam a cada sessão do aplicativo.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import Hashable


class DuplicateExecutionError(RuntimeError):
    """Disparado quando a mesma etapa é executada mais de uma vez no evento."""


class ExecutionCounter:
    """Contador thread-safe por etapa/evento com limite opcional."""

    _lock = Lock()
    _counts: dict[tuple[str, Hashable], int] = defaultdict(int)

    @classmethod
    def record(cls, stage: str, event_id: Hashable, *, max_calls: int | None = None) -> int:
        key = (str(stage), event_id)
        with cls._lock:
            cls._counts[key] += 1
            count = cls._counts[key]
        print(f"[CALL GUARD] stage={stage} event={event_id} count={count}")
        if max_calls is not None and count > max_calls:
            raise DuplicateExecutionError(
                f"Execução duplicada detectada: stage={stage!r}, event={event_id!r}, "
                f"count={count}, max={max_calls}"
            )
        return count

    @classmethod
    def count(cls, stage: str, event_id: Hashable) -> int:
        with cls._lock:
            return cls._counts.get((str(stage), event_id), 0)

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._counts.clear()


@dataclass
class _RecentEvent:
    signature: Hashable
    timestamp: float


class DuplicateEventGuard:
    """Bloqueia callbacks idênticos disparados em uma janela muito curta.

    É útil para proteger a UI contra listener registrado duas vezes, clique duplo
    involuntário ou hot-reload que mantenha dois handlers vivos.
    """

    def __init__(self, dedupe_window_seconds: float = 0.75):
        self.dedupe_window_seconds = float(dedupe_window_seconds)
        self._lock = Lock()
        self._recent: dict[str, _RecentEvent] = {}

    def reset(self) -> None:
        with self._lock:
            self._recent.clear()

    def allow(self, name: str, signature: Hashable) -> bool:
        now = monotonic()
        with self._lock:
            previous = self._recent.get(name)
            if (
                previous is not None
                and previous.signature == signature
                and now - previous.timestamp <= self.dedupe_window_seconds
            ):
                print(
                    f"[DUPLICATE GUARD] callback bloqueado name={name} "
                    f"window={self.dedupe_window_seconds:.2f}s"
                )
                return False
            self._recent[name] = _RecentEvent(signature=signature, timestamp=now)
            return True
