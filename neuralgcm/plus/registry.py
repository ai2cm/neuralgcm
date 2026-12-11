"""Registries of configuration types selected by name in YAML."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Generic, TypeVar

import dacite

T = TypeVar('T')


class Registry(Generic[T]):
  """Configuration types of one kind, keyed by the names YAML selects them by.

  A selector in a configuration names a `type` and gives that type's
  parameters as a mapping, as in

    network:
      type: epd
      config: {hidden_size: 384, num_process_blocks: 5}
  """

  def __init__(self, kind: str):
    self._kind = kind
    self._types: dict[str, type[T]] = {}

  def register(self, name: str) -> Callable[[type[T]], type[T]]:
    """Registers a configuration type under `name`."""

    def decorator(cls: type[T]) -> type[T]:
      if name in self._types:
        raise ValueError(f'{self._kind} type {name!r} is already registered.')
      self._types[name] = cls
      return cls

    return decorator

  def from_dict(self, name: str, config: Mapping[str, Any]) -> T:
    """Returns the configuration of type `name` with parameters `config`."""
    if name not in self._types:
      raise ValueError(
          f'Unknown {self._kind} type {name!r}, available:'
          f' {sorted(self._types)}.'
      )
    return dacite.from_dict(
        self._types[name], dict(config), config=dacite.Config(strict=True)
    )
