"""Rollouts run on each device's samples, without data exchanged in their loops.

Left to XLA's sharding propagation, a rollout sharded over the batch and
ensemble axes of a mesh can be compiled with collectives inside its time
loop, though its samples are independent: all-gathers over the batch axis in
the dycore's spectral transforms. A device that waits in such a collective
for devices that do not reach it deadlocks the program.

Rollouts here instead run under `jax.shard_map`, each device running its own
samples as a program of one device, and their compiled programs are checked
for collectives (`compile_without_collectives`), raising rather than risking a
deadlock. Fields are split into arrays, whose sizes shard_map changes, and
joined back with the coordinates of their shards (`split_fields`,
`join_fields`, `resized`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import logging
import re

import coordax as cx
import jax

# Ops that exchange data between devices, as named in compiled HLO. XLA
# compiles `send` and `recv` from collective permutes, and from transfers to
# and from the host, which are not between devices.
_COLLECTIVES = (
    'all-gather',
    'all-reduce',
    'all-to-all',
    'ragged-all-to-all',
    'collective-permute',
    'collective-broadcast',
    'reduce-scatter',
    'send',
    'recv',
)
# An instruction's op follows its result shape, as in
# `%x = f32[8]{0} all-gather(%y), ...`; asynchronous ops are counted by their
# start, as in `all-gather-start(`, not their `-done`.
_COLLECTIVE_OP = re.compile(r'\s(' + '|'.join(_COLLECTIVES) + r')(-start)?\(')


def _collective(line: str) -> str | None:
  """Returns the collective of a line of HLO text, if it has one."""
  match = _COLLECTIVE_OP.search(line)
  if match is None or 'is_host_transfer=true' in line:
    return None
  return match.group(1)


def collective_counts(hlo_text: str) -> dict[str, int]:
  """Returns the number of each collective op in compiled HLO text."""
  counts = dict.fromkeys(_COLLECTIVES, 0)
  for line in hlo_text.splitlines():
    if op := _collective(line):
      counts[op] += 1
  return counts


def collective_sources(hlo_text: str, limit: int = 10) -> list[str]:
  """Returns where up to `limit` collectives of compiled HLO text come from.

  Each is the op, with the jax operation and source line of its metadata.
  """
  sources = []
  for line in hlo_text.splitlines():
    if not (op := _collective(line)):
      continue
    op_name = re.search(r'op_name="([^"]*)"', line)
    source_file = re.search(r'source_file="([^"]*)"', line)
    source_line = re.search(r'source_line=(\d+)', line)
    where = op_name.group(1) if op_name else 'no op_name'
    if source_file:
      where += f' at {source_file.group(1)}'
      if source_line:
        where += f':{source_line.group(1)}'
    sources.append(f'{op}: {where}')
    if len(sources) == limit:
      break
  return sources


def hlo_text(compiled: jax.stages.Compiled) -> str:
  """Returns the HLO text of a compiled program."""
  text = compiled.as_text()
  if text is None:
    raise ValueError('The compiled program has no HLO text to check.')
  return text


def compile_without_collectives(
    fn: jax.stages.Wrapped, args: Sequence[object], description: str
) -> jax.stages.Compiled:
  """Returns jitted `fn` compiled for `args`, raising if it has collectives.

  The collectives of the program are logged, with the sources of the first
  ones.

  Args:
    fn: A jitted function.
    args: Arguments the program is compiled for.
    description: What the program is, for the log and the error.
  """
  compiled = fn.lower(*args).compile()
  hlo = hlo_text(compiled)
  counts = {op: n for op, n in collective_counts(hlo).items() if n}
  sources = collective_sources(hlo)
  logging.info(
      '%s: compiled, collectives %s%s',
      description,
      counts or 'none',
      ''.join(f'\n  {s}' for s in sources),
  )
  if counts:
    raise RuntimeError(
        f'{description} has collectives {counts}, though it runs each'
        ' device independently. Running it could deadlock. The first ones'
        ' come from:\n  '
        + '\n  '.join(sources)
    )
  return compiled


def shard_map(
    fn: Callable[..., object],
    mesh: jax.sharding.Mesh | None,
    in_specs: object,
    out_specs: object,
) -> Callable[..., object]:
  """Returns `fn` run on each device's shards, or on all without a mesh."""
  if mesh is None:
    return fn
  # Samples are independent, so no value is shared across devices and the
  # check of which values vary across them is not needed. It also rejects
  # terrax's diagnostics, whose `lax.cond` branches differ in whether their
  # output varies (a broadcast constant against a per-sample value).
  return jax.shard_map(
      fn,
      mesh=mesh,
      in_specs=in_specs,
      out_specs=out_specs,
      check_vma=False,
  )


def field_spec(
    coord: cx.Coordinate, axes: Sequence[str] = ('batch', 'ensemble')
) -> jax.sharding.PartitionSpec:
  """Returns the sharding of a field's dimensions named like mesh `axes`."""
  return jax.sharding.PartitionSpec(
      *[dim if dim in axes else None for dim in coord.dims]
  )


def resized(
    coord: cx.Coordinate, axes: Mapping[str, cx.Coordinate]
) -> cx.Coordinate:
  """Returns `coord` with its axes of the dimensions of `axes` replaced."""
  # Axes of a coordinate of several dimensions compose back into it.
  parts = []
  for dim, axis in zip(coord.dims, coord.axes):
    # Dimensions without a name are not those of `axes`.
    parts.append(axis if dim is None else axes.get(dim, axis))
  return cx.coords.compose(*parts)


def split_fields(tree) -> tuple[object, list[cx.Coordinate], list[jax.Array]]:
  """Returns the structure, coordinates and arrays of a tree of fields.

  shard_map splits arrays, not fields, whose coordinates hold their sizes.
  """
  fields, treedef = jax.tree.flatten(tree, is_leaf=cx.is_field)
  for field in fields:
    if not cx.is_field(field):
      raise ValueError(f'A tree of fields has a non-field leaf: {field}')
  return treedef, [f.coordinate for f in fields], [f.data for f in fields]


def join_fields(treedef, coords, arrays):
  """Returns the tree of fields of `split_fields`."""
  return jax.tree.unflatten(
      treedef, [cx.field(a, c) for a, c in zip(arrays, coords)]
  )
