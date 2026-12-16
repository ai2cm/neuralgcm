"""Neural networks applied to each grid column, selected by type name.

A column network runs once per horizontal grid point, with the same weights
at every point, and sees only that point's column. terrax builds them as
`towers.ForwardTower`s.

Networks are column-only by design: a learned component sees neighboring
columns only through its features.
"""

from __future__ import annotations

import abc
from collections.abc import Mapping
import dataclasses
import functools
from typing import Any

import coordax as cx
from flax import nnx
from neuralgcm.plus import registry
from terrax.core import standard_layers
from terrax.core import towers


class ColumnNetworkConfig(abc.ABC):
  """Configuration of a network mapping each column's features to outputs.

  The network sees one flat vector of input channels per grid column and
  returns one flat vector of output channels.
  """

  @abc.abstractmethod
  def column_network_factory(self) -> towers.ForwardTowerFactory:
    """Returns a factory of column networks taking input and output sizes."""


def check_positive(**values: float) -> None:
  """Raises if any of the named values is not positive."""
  if bad := {k: v for k, v in values.items() if v <= 0}:
    raise ValueError(f'Must be positive: {bad}.')


NETWORKS: registry.Registry[ColumnNetworkConfig] = registry.Registry('Network')


@NETWORKS.register('epd')
@dataclasses.dataclass
class EpdConfig(ColumnNetworkConfig):
  """Encode-process-decode network of residual MLP blocks.

  Parameters:
    hidden_size: Width of the latent vector and of the MLP hidden layers.
    num_process_blocks: Number of residual MLP blocks.
    n_hidden_layers: Hidden layers of each MLP block.
  """

  hidden_size: int
  num_process_blocks: int
  n_hidden_layers: int = 3

  def __post_init__(self):
    check_positive(
        hidden_size=self.hidden_size,
        num_process_blocks=self.num_process_blocks,
        n_hidden_layers=self.n_hidden_layers,
    )

  def column_network_factory(self) -> towers.ForwardTowerFactory:
    mlp_factory = functools.partial(
        standard_layers.MlpUniform,
        hidden_size=self.hidden_size,
        n_hidden_layers=self.n_hidden_layers,
    )
    net_factory = functools.partial(
        standard_layers.Epd.build_using_factories,
        # As in demo_hybrid_atmosphere_config: Linear is a valid layer factory.
        encode_factory=nnx.Linear,  # pyrefly: ignore[bad-argument-type]
        decode_factory=nnx.Linear,  # pyrefly: ignore[bad-argument-type]
        process_factory=mlp_factory,
        latent_size=self.hidden_size,
        num_process_blocks=self.num_process_blocks,
    )
    return functools.partial(
        towers.ForwardTower.build_using_factories,
        inputs_in_dims=('channel',),
        out_dims=('channel',),
        apply_remat=False,
        neural_net_factory=net_factory,
    )


@dataclasses.dataclass
class NetworkSelector:
  """A column network chosen by type name.

  Parameters:
    type: Registered network type, e.g. `epd`.
    config: Parameters of the network type.
  """

  type: str
  config: Mapping[str, Any] = dataclasses.field(default_factory=dict)

  def __post_init__(self):
    self._network = NETWORKS.from_dict(self.type, self.config)

  @property
  def network(self) -> ColumnNetworkConfig:
    """The configuration of the selected network type."""
    return self._network

  def column_network_factory(self) -> towers.ForwardTowerFactory:
    return self._network.column_network_factory()


@dataclasses.dataclass
class LevelCnnConfig:
  """1D convolutional network along the vertical levels of each column.

  Parameters:
    channels: Channels of each hidden layer.
    kernel_size: Width of every convolution kernel, in levels.
  """

  channels: list[int]
  kernel_size: int

  def __post_init__(self):
    if not self.channels:
      raise ValueError('LevelCnnConfig needs at least one channels entry.')
    check_positive(
        kernel_size=self.kernel_size,
        **{f'channels[{i}]': c for i, c in enumerate(self.channels)},
    )

  def column_network_factory(
      self, levels: cx.Coordinate
  ) -> towers.ForwardTowerFactory:
    return functools.partial(
        towers.ForwardTower.build_using_factories,
        inputs_in_dims=('channel', levels),
        out_dims=('channel', levels),
        apply_remat=True,
        neural_net_factory=functools.partial(
            standard_layers.CnnLevel,
            channels=tuple(self.channels),
            kernel_sizes=self.kernel_size,
        ),
    )
