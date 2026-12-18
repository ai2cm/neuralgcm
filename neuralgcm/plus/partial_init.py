"""Copies variables of one model into another of a partly different structure.

A warm start from a checkpoint of another model (`train.InitConfig` with
`new_parameters`) copies each of the checkpoint's parameters and normalization
statistics into the variable of the same name of the new model, and leaves the
new model's other variables, which the config names as new, as they are.
Variables are named by their paths, see `training.variable_name`.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import fnmatch

from flax import nnx
import jax
import jax.numpy as jnp
from neuralgcm.plus import training
import numpy as np


@dataclasses.dataclass(frozen=True)
class Copied:
  """Names of the variables `copy_matching` copied and left as they were.

  Attributes:
    matched: Names of the variables set from the source, sorted.
    new: Names of the variables left at their values in the target, which
      patterns of new variables match, sorted.
  """

  matched: list[str]
  new: list[str]


def is_new(name: str, patterns: Sequence[str]) -> bool:
  """Returns whether a pattern of `patterns` matches the variable `name`.

  Patterns are shell-style globs over whole names, as
  `train.TrainableParametersConfig` matches them.
  """
  return any(fnmatch.fnmatchcase(name, p) for p in patterns)


def _describe(value) -> list[tuple[tuple[int, ...], str]]:
  """Returns the shape and dtype of each leaf of a variable's value."""
  return [(tuple(x.shape), str(x.dtype)) for x in jax.tree.leaves(value)]


def _place_like(value, current):
  """Returns `value` placed as `current`: committed to its devices, or not."""
  if not isinstance(current, jax.Array):
    return value
  if current.committed:
    return jax.device_put(value, current.sharding)
  # An uncommitted array, such as those of a model before training places
  # it, lets jitted functions place it with their other arguments.
  return jnp.asarray(np.asarray(value))


def copy_matching(
    source: nnx.State,
    target: nnx.State,
    new_patterns: Sequence[str],
    kind: str,
) -> tuple[nnx.State, Copied]:
  """Returns `target` with the values of `source`'s variables of the same names.

  Every variable of `source` must have a variable of the same name in
  `target`, of values of the same tree structure, shapes and dtypes, and every
  variable of `target` must have one in `source`, unless a pattern of
  `new_patterns` matches its name. Variables that patterns match keep their
  values in `target`, and must not be in `source`, so that patterns cannot
  leave a variable of `source` behind. Copied arrays are placed as the arrays
  of `target` they replace, see `_place_like`.

  Args:
    source: Variables to copy, such as the parameters of a checkpoint.
    target: Variables of the same kind of the model to copy them into.
    new_patterns: Patterns of the names of the variables of `target` that
      `source` does not have, see `is_new`.
    kind: What the variables are, such as 'parameter', for errors.

  Returns:
    `target` with copied values, and the names copied and left new.

  Raises:
    ValueError: If any variable is unmatched or mismatched as above.
  """
  values = {
      training.variable_name(path): variable.get_value()
      for path, variable in nnx.to_flat_state(source)
  }
  flat = []
  matched, new, missing, mismatched, unexpected = [], [], [], [], []
  descriptions = []
  for path, variable in nnx.to_flat_state(target):
    name = training.variable_name(path)
    if is_new(name, new_patterns):
      if name in values:
        unexpected.append(name)
      new.append(name)
      flat.append((path, variable))
      continue
    if name not in values:
      missing.append(name)
      continue
    value, current = values[name], variable.get_value()
    if jax.tree.structure(value) != jax.tree.structure(current) or _describe(
        value
    ) != _describe(current):
      mismatched.append(name)
      descriptions.append(
          f'{name}: {_describe(value)} in the source, {_describe(current)}'
          ' in the model'
      )
      continue
    placed = jax.tree.map(_place_like, value, current)
    flat.append((path, variable.replace(placed)))
    matched.append(name)
  unused = sorted(set(values) - {*matched, *mismatched, *unexpected})
  errors = []
  for names, what in [
      (unused, f'Source {kind}s with no {kind} of the same name in the model'),
      (
          missing,
          (
              f'Model {kind}s missing from the source, which new_parameters'
              ' does not name'
          ),
      ),
      (descriptions, f'{kind.capitalize()}s of other shapes or dtypes'),
      (unexpected, f'Source {kind}s that new_parameters names as new'),
  ]:
    if names:
      errors.append(f'{what} ({len(names)}): {sorted(names)}')
  if errors:
    raise ValueError(
        f'The {kind}s of the source do not match those of the model: '
        + '; '.join(errors)
    )
  return nnx.from_flat_state(flat), Copied(sorted(matched), sorted(new))
