"""Tests for `coupled.model`."""

from absl.testing import absltest
import coordax as cx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import model_api
from neuralgcm.plus import training
from neuralgcm.plus import training_test_utils
from neuralgcm.plus.coupled import model as coupled
import numpy as np
import pytest
from terrax.core import coordinates
from terrax.core import dynamic_io
from terrax.metrics import aggregation
from terrax.metrics import deterministic_losses
from terrax.metrics import evaluators

_HOUR = np.timedelta64(1, 'h')


class _Adder(model_api.ModelABC[cx.Field]):
  """A component whose state is a number, to which a step adds its forcings.

  It observes its state as variable `x` of dataset `name`, and reads variable
  `x` of each of the forcing datasets `reads`. Its observation also adds `x`
  of each of the forcing datasets `reads_when_observed`, and is of dtype
  `observed_dtype` if that is given.
  """

  def __init__(
      self,
      name: str,
      initial: float,
      reads: tuple[str, ...] = (),
      reads_when_initialized: tuple[str, ...] = (),
      reads_when_observed: tuple[str, ...] = (),
      observed_dtype: type | None = None,
      timestep: np.timedelta64 = _HOUR,
  ):
    self.name = name
    self.initial = initial
    self.reads = reads
    self.reads_when_initialized = reads_when_initialized
    self.reads_when_observed = reads_when_observed
    self.observed_dtype = observed_dtype
    self._timestep = timestep

  @property
  def timestep(self):
    return self._timestep

  @property
  def inputs_spec(self):
    return {}

  @property
  def forcings_spec(self):
    spec = {'x': cx.Scalar(), 'time': cx.Scalar()}
    keys = (
        *self.reads_when_initialized,
        *self.reads,
        *self.reads_when_observed,
    )
    return {key: spec for key in keys}

  @property
  def initial_forcings_spec(self):
    return {key: self.forcings_spec[key] for key in self.reads_when_initialized}

  @property
  def observation_forcings_spec(self):
    spec = {key: self.forcings_spec[key] for key in self.reads_when_observed}
    return {self.name: spec}

  def _read(self, forcings, keys):
    """Returns the sum of `x` of datasets `keys` at a time of the model."""
    # Forcings are read at the model's time, as `forcings.sliced_forcings` does.
    # coordax annotates `field` for arrays only, but takes a datetime.
    time = cx.field(jdt.to_datetime('2020-01-01T00'))  # pyrefly: ignore[bad-argument-type]
    total = cx.field(jnp.zeros(()))
    for key in keys:
      data = forcings[key]
      total += cx.cmap(dynamic_io.slice_data_by_time)(
          time, data['time'].untag('timedelta'), data['x'].untag('timedelta')
      )
    return total

  def initial_state(self, inputs, forcings, rng):
    return self.initial + self._read(forcings, self.reads_when_initialized)

  def step(self, state, forcings):
    return state + self._read(forcings, self.reads)

  def observe(self, state, queries, forcings):
    value = state + self._read(forcings, self.reads_when_observed)
    if self.observed_dtype is not None:
      value = cx.cmap(lambda x: x.astype(self.observed_dtype))(value)
    return {self.name: {name: value for name in queries[self.name]}}

  def shard_state(self, state, mesh):
    return state


def _forcing(value: float) -> dict[str, cx.Field]:
  """A forcing dataset whose `x` is `value` at one time."""
  timedelta = coordinates.TimeDelta(np.zeros(1, 'timedelta64[h]'))
  # coordax annotates `field` for arrays only, but takes a datetime.
  time = cx.field(jdt.to_datetime('2020-01-01T00'))  # pyrefly: ignore[bad-argument-type]
  return {
      'x': cx.field(np.full(1, value, np.float32), timedelta),
      'time': time.broadcast_like(timedelta),
  }


def _two_way(order: tuple[str, ...] = ('a', 'b')) -> coupled.CoupledModel:
  """Components `a` and `b`, each adding the other's state to its own."""
  components = {
      'a': _Adder('a', 1.0, reads=('b',)),
      'b': _Adder('b', 10.0, reads=('a',)),
  }
  return coupled.CoupledModel(
      {name: components[name] for name in order},
      [
          coupled.Coupling('a', 'b', data_key='a'),
          coupled.Coupling('b', 'a', data_key='b'),
      ],
  )


def _mean_coupled(
    order: tuple[str, ...], mean_interval: np.timedelta64 = 2 * _HOUR
) -> coupled.CoupledModel:
  """`a` grows 1 a step from 1; `b` adds the mean of `a` over an interval."""
  components = {
      'a': _Adder('a', 1.0, reads=('data',)),
      'b': _Adder('b', 0.0, reads=('a',)),
  }
  return coupled.CoupledModel(
      {name: components[name] for name in order},
      [coupled.Coupling('a', 'b', data_key='a', mean_interval=mean_interval)],
  )


def _values(model, state, forcings=None) -> dict[str, float]:
  """Returns the observed state of each component of `model`."""
  queries = {name: {'x': cx.Scalar()} for name in model.components}
  observed = model.observe(state, queries, forcings or {})
  return {name: float(observed[name]['x'].data) for name in queries}


def _rollout(model, steps: int, forcings=None) -> dict[str, float]:
  state = model.initial_state({}, forcings or {}, cx.field(jax.random.key(0)))
  for _ in range(steps):
    state = model.step(state, forcings or {})
  return _values(model, state, forcings)


_OCEAN_KEY = demo_test_utils.OCEAN_KEY


class _FreezingOcean(model_api.ModelABC[dict[str, cx.Field]]):
  """A stand-in ocean, from inputs, whose sea ice cover grows 0.1 a step."""

  @property
  def timestep(self):
    return _HOUR

  @property
  def inputs_spec(self):
    return {}

  @property
  def forcings_spec(self):
    return {}

  @property
  def initial_forcings_spec(self):
    return {}

  @property
  def observation_forcings_spec(self):
    return {_OCEAN_KEY: {}}

  def initial_state(self, inputs, forcings, rng):
    return dict(inputs[_OCEAN_KEY])

  def step(self, state, forcings):
    return state | {'sea_ice_cover': state['sea_ice_cover'] + 0.1}

  def observe(self, state, queries, forcings):
    return {_OCEAN_KEY: {name: state[name] for name in queries[_OCEAN_KEY]}}

  def shard_state(self, state, mesh):
    return state


def _ocean_surface(ice_growth: float = 0.0) -> dict[str, cx.Field]:
  """The sea surface at the first time of the test forcings.

  Args:
    ice_growth: Added to the sea ice cover.
  """
  surface = {
      name: field.isel(timedelta=0)
      for name, field in demo_test_utils.forcings(1)[_OCEAN_KEY].items()
      if name != 'time'
  }
  return surface | {'sea_ice_cover': surface['sea_ice_cover'] + ice_growth}


def _ocean_forcings(ice_growth: float) -> dict[str, dict[str, cx.Field]]:
  """Forcings with the sea surface of `_ocean_surface` at their one time."""
  forcings = demo_test_utils.forcings(1)
  timedelta = cx.get_coordinate(forcings[_OCEAN_KEY]['time'])
  surface = {
      name: field.broadcast_like(cx.coords.compose(timedelta, field.coordinate))
      for name, field in _ocean_surface(ice_growth).items()
  }
  return {_OCEAN_KEY: forcings[_OCEAN_KEY] | surface}


def _arrays(tree) -> list[np.ndarray]:
  """Returns the arrays of `tree`, with random keys as their data."""
  return [
      np.asarray(
          jax.random.key_data(x)
          if jnp.issubdtype(x.dtype, jax.dtypes.prng_key)
          else x
      )
      for x in jax.tree.leaves(tree)
  ]


class CoupledModelTest(absltest.TestCase):

  @pytest.mark.slow
  def test_atmosphere_reads_coupled_ocean_surface(self):
    atmosphere = training_test_utils.tiny_model()
    model = coupled.CoupledModel(
        {'ocean': _FreezingOcean(), 'atmosphere': atmosphere},
        [coupled.Coupling('ocean', 'atmosphere', data_key=_OCEAN_KEY)],
    )
    self.assertEqual(model.forcings_spec, {})
    inputs = {'nondim_atmosphere_prognostics': demo_test_utils.prognostics(0)}
    rng = cx.field(jax.random.key(0))

    state = model.initial_state(
        inputs | {_OCEAN_KEY: _ocean_surface()}, {}, rng
    )
    for _ in range(2):
      state = model.step(state, {})

    # The ocean is listed first, so the atmosphere steps with the sea surface
    # at the end of each step: sea ice cover grown by 0.1 in the first and
    # 0.2 in the second. Its key is the second of the keys split for the two components.
    atmosphere_rng = cx.field(jax.random.split(jax.random.key(0), 2)[1])
    expected = atmosphere.initial_state(
        inputs, _ocean_forcings(0.0), atmosphere_rng
    )
    lagged = atmosphere.step(expected, _ocean_forcings(0.0))
    expected = atmosphere.step(expected, _ocean_forcings(0.1))
    expected = atmosphere.step(expected, _ocean_forcings(0.2))
    actual = _arrays(state.components['atmosphere'])
    self.assertTrue(all(np.isfinite(x).all() for x in actual))
    # The same computation on the same values, so equal up to the rounding of
    # float32 operations that XLA may order differently.
    for x, y in zip(actual, _arrays(expected), strict=True):
      np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6)
    # The atmosphere depends on the sea ice cover it reads, so the match
    # above is of the cover that the coupling supplied.
    first_step = atmosphere.step(
        atmosphere.initial_state(inputs, _ocean_forcings(0.0), atmosphere_rng),
        _ocean_forcings(0.1),
    )
    self.assertTrue(
        any(
            not np.array_equal(x, y)
            for x, y in zip(_arrays(first_step), _arrays(lagged), strict=True)
        )
    )

  def test_steps_components_in_listed_order(self):
    # `a` steps first, with `b` at the start of the step: 1 + 10 = 11. `b`
    # then steps with `a` at the end of the step: 10 + 11 = 21.
    self.assertEqual(_rollout(_two_way(), 1), {'a': 11.0, 'b': 21.0})
    # Then 11 + 21 = 32 and 21 + 32 = 53.
    self.assertEqual(_rollout(_two_way(), 2), {'a': 32.0, 'b': 53.0})

  def test_listed_order_sets_which_component_lags(self):
    # `b` steps first: 10 + 1 = 11, then `a`: 1 + 11 = 12.
    actual = _rollout(_two_way(('b', 'a')), 1)
    self.assertEqual(actual, {'b': 11.0, 'a': 12.0})

  def test_initializes_sources_of_initial_forcings_first(self):
    # `b` is listed first, but is initialized from `a`: 10 + 1 = 11.
    model = coupled.CoupledModel(
        {
            'b': _Adder('b', 10.0, reads_when_initialized=('a',)),
            'a': _Adder('a', 1.0),
        },
        [coupled.Coupling('a', 'b', data_key='a')],
    )
    self.assertEqual(_rollout(model, 0), {'b': 11.0, 'a': 1.0})

  def test_observes_sources_that_read_coupled_forcings(self):
    # The observation of `a` adds `b`, so `b` is observed first although `a`
    # is listed first: `b` reads 1 + 10 = 11 of `a` once both are initialized.
    model = coupled.CoupledModel(
        {
            'a': _Adder('a', 1.0, reads_when_observed=('b',)),
            'b': _Adder('b', 10.0, reads=('a',)),
        },
        [
            coupled.Coupling('a', 'b', data_key='a'),
            coupled.Coupling('b', 'a', data_key='b'),
        ],
    )
    self.assertEqual(_rollout(model, 0), {'a': 11.0, 'b': 10.0})
    # `a` steps and stays 1, observed by `b` as 1 + 10 = 11, so `b` steps to
    # 10 + 11 = 21, and `a` is then observed as 1 + 21 = 22.
    self.assertEqual(_rollout(model, 1), {'a': 22.0, 'b': 21.0})

  def test_observation_cycle_raises(self):
    with self.assertRaisesRegex(ValueError, 'cannot be initialized'):
      coupled.CoupledModel(
          {
              'a': _Adder('a', 1.0, reads_when_observed=('b',)),
              'b': _Adder('b', 10.0, reads_when_observed=('a',)),
          },
          [
              coupled.Coupling('a', 'b', data_key='a'),
              coupled.Coupling('b', 'a', data_key='b'),
          ],
      )

  def test_initialization_cycle_raises(self):
    with self.assertRaisesRegex(ValueError, 'cannot be initialized'):
      coupled.CoupledModel(
          {
              'a': _Adder('a', 1.0, reads_when_initialized=('b',)),
              'b': _Adder('b', 10.0, reads_when_initialized=('a',)),
          },
          [
              coupled.Coupling('a', 'b', data_key='a'),
              coupled.Coupling('b', 'a', data_key='b'),
          ],
      )

  def test_three_components(self):
    # A chain a -> b -> c: each step, `b` adds `a` and then `c` adds `b`.
    model = coupled.CoupledModel(
        {
            'a': _Adder('a', 1.0),
            'b': _Adder('b', 10.0, reads=('a',)),
            'c': _Adder('c', 100.0, reads=('b',)),
        },
        [
            coupled.Coupling('a', 'b', data_key='a'),
            coupled.Coupling('b', 'c', data_key='b'),
        ],
    )
    self.assertEqual(_rollout(model, 2), {'a': 1.0, 'b': 12.0, 'c': 123.0})

  def test_reads_uncoupled_forcings_from_data(self):
    model = coupled.CoupledModel(
        {
            'a': _Adder('a', 1.0, reads=('data',)),
            'b': _Adder('b', 10.0, reads=('a', 'data')),
        },
        [coupled.Coupling('a', 'b', data_key='a')],
    )
    spec = {'x': cx.Scalar(), 'time': cx.Scalar()}
    self.assertEqual(model.forcings_spec, {'data': spec})
    # `a`: 1 + 5 = 6, then `b`: 10 + 6 + 5 = 21.
    actual = _rollout(model, 1, {'data': _forcing(5.0)})
    self.assertEqual(actual, {'a': 6.0, 'b': 21.0})

  def test_coupling_replaces_data_of_its_target_only(self):
    # `b` reads dataset `a` from the coupling; `c` reads it from data.
    model = coupled.CoupledModel(
        {
            'a': _Adder('a', 1.0),
            'b': _Adder('b', 10.0, reads=('a',)),
            'c': _Adder('c', 100.0, reads=('a',)),
        },
        [coupled.Coupling('a', 'b', data_key='a')],
    )
    self.assertEqual(list(model.forcings_spec), ['a'])
    actual = _rollout(model, 1, {'a': _forcing(5.0)})
    self.assertEqual(actual, {'a': 1.0, 'b': 11.0, 'c': 105.0})

  def test_source_data_key_names_the_observations(self):
    model = coupled.CoupledModel(
        {'a': _Adder('a', 1.0), 'b': _Adder('b', 10.0, reads=('from_a',))},
        [coupled.Coupling('a', 'b', data_key='from_a', source_data_key='a')],
    )
    self.assertEqual(_rollout(model, 1), {'a': 1.0, 'b': 11.0})

  def test_target_reads_mean_over_interval(self):
    # `a` is 2, 3, 4, 5 after its steps. `b`, listed after it, adds the
    # initial 1 until the first two-hour interval is whole, then the mean of
    # that interval, 2.5, twice, then the mean of the next, 4.5.
    model = _mean_coupled(('a', 'b'))
    forcings = {'data': _forcing(1.0)}
    expected = [1.0, 3.5, 6.0, 10.5]
    for steps, b in enumerate(expected, start=1):
      with self.subTest(steps=steps):
        actual = _rollout(model, steps, forcings)
        self.assertEqual(actual, {'a': 1.0 + steps, 'b': b})

  def test_target_listed_first_reads_mean_a_step_later(self):
    # `b` steps before `a` is observed, so adds 1, 1, 2.5, 2.5.
    model = _mean_coupled(('b', 'a'))
    forcings = {'data': _forcing(1.0)}
    for steps, b in enumerate([1.0, 2.0, 4.5, 7.0], start=1):
      with self.subTest(steps=steps):
        self.assertEqual(_rollout(model, steps, forcings)['b'], b)

  def test_mean_over_one_step_is_the_latest_observation(self):
    # `b` adds `a` at the end of each step: 2, then 3.
    model = _mean_coupled(('a', 'b'), mean_interval=_HOUR)
    actual = _rollout(model, 2, {'data': _forcing(1.0)})
    self.assertEqual(actual, {'a': 3.0, 'b': 5.0})

  def test_target_receives_the_total_of_the_source(self):
    # Over three-hour intervals `b` adds the initial 1 for two steps, then
    # the mean of each whole interval for three: after eight steps, all that
    # `a` was over its first six, 2 + 3 + ... + 7.
    model = _mean_coupled(('a', 'b'), mean_interval=3 * _HOUR)
    actual = _rollout(model, 8, {'data': _forcing(1.0)})
    self.assertEqual(actual['b'], 2 * 1.0 + sum(range(2, 8)))

  def test_mean_and_latest_couplings_of_one_source(self):
    # `b` adds the two-hour mean of `a` and `c` its latest value: after two
    # steps 1 + 2.5 and 2 + 3.
    model = coupled.CoupledModel(
        {
            'a': _Adder('a', 1.0, reads=('data',)),
            'b': _Adder('b', 0.0, reads=('a',)),
            'c': _Adder('c', 0.0, reads=('a',)),
        },
        [
            coupled.Coupling('a', 'b', data_key='a', mean_interval=2 * _HOUR),
            coupled.Coupling('a', 'c', data_key='a'),
        ],
    )
    actual = _rollout(model, 2, {'data': _forcing(1.0)})
    self.assertEqual(actual, {'a': 3.0, 'b': 3.5, 'c': 5.0})

  def test_mean_of_integers_raises(self):
    model = coupled.CoupledModel(
        {
            'a': _Adder('a', 1.0, observed_dtype=jnp.int32),
            'b': _Adder('b', 0.0, reads=('a',)),
        },
        [coupled.Coupling('a', 'b', data_key='a', mean_interval=2 * _HOUR)],
    )
    with self.assertRaisesRegex(ValueError, "'a'.*int32.*floating"):
      model.initial_state({}, {}, cx.field(jax.random.key(0)))

  def test_invalid_mean_intervals_raise(self):
    with self.assertRaisesRegex(ValueError, 'not a multiple of the timestep'):
      _mean_coupled(('a', 'b'), mean_interval=np.timedelta64(90, 'm'))
    with self.assertRaisesRegex(ValueError, 'must be positive'):
      coupled.Coupling('a', 'b', data_key='a', mean_interval=0 * _HOUR)

  def test_observes_queried_components_only(self):
    model = _two_way()
    state = model.initial_state({}, {}, cx.field(jax.random.key(0)))
    observed = model.observe(state, {'b': {'x': cx.Scalar()}}, {})
    self.assertEqual(list(observed), ['b'])
    with self.assertRaisesRegex(ValueError, r"No component observes \['c'\]"):
      model.observe(state, {'c': {'x': cx.Scalar()}}, {})

  def test_invalid_models_raise(self):
    a = _Adder('a', 1.0, reads=('b',))
    b = _Adder('b', 10.0, reads=('a',))
    cases = [
        ('at least one component', {}, []),
        (
            'share one timestep',
            {'a': a, 'b': _Adder('b', 10.0, timestep=2 * _HOUR)},
            [],
        ),
        ("both observe 'a'", {'a': a, 'other': _Adder('a', 0.0)}, []),
        (
            "names component 'c'",
            {'a': a, 'b': b},
            [coupled.Coupling('c', 'b', data_key='a')],
        ),
        (
            "'a' reads no forcing dataset 'c'",
            {'a': a, 'b': b},
            [coupled.Coupling('b', 'a', data_key='c')],
        ),
        (
            "'b' does not observe 'a'",
            {'a': a, 'b': b, 'c': _Adder('c', 0.0, reads=('a',))},
            [coupled.Coupling('b', 'c', data_key='a')],
        ),
        (
            "Several couplings supply 'b'",
            {'a': a, 'b': b},
            [
                coupled.Coupling('b', 'a', data_key='b'),
                coupled.Coupling('b', 'a', data_key='b'),
            ],
        ),
    ]
    for regex, components, couplings in cases:
      with self.subTest(regex):
        with self.assertRaisesRegex(ValueError, regex):
          coupled.CoupledModel(components, couplings)
    with self.assertRaisesRegex(ValueError, 'both its source and its target'):
      coupled.Coupling('a', 'a', data_key='a')

  def test_trains_like_a_single_model(self):
    # A rollout of the training harness, over a batch and an ensemble, scores
    # `a` hourly against zeros: the mean of 11**2 and 32**2.
    hours = coordinates.TimeDelta(np.arange(3) * _HOUR)
    batch = cx.SizedAxis('batch', 1)
    ensemble = cx.SizedAxis('ensemble', 2)
    inputs = {'a': {'x': cx.field(np.zeros((1, 3), np.float32), batch, hours)}}
    evaluator = evaluators.Evaluator(
        metrics={'mse': deterministic_losses.MSE()},
        aggregators={
            'mse': aggregation.Aggregator(
                dims_to_reduce=('ensemble', 'batch'), weight_by=[], scale_by=[]
            )
        },
    )
    (agg_states,) = training.rollout_aggregations(
        _two_way(),
        inputs,
        {},
        cx.field(jax.random.split(jax.random.key(0), (1, 2)), batch, ensemble),
        [evaluators.NestedEvaluators({'a': evaluator})],
        {'a': {'x': cx.Scalar()}},
    )
    actual = agg_states['a']['mse'].mean_statistics()['SquaredError']['x']
    # Integers that float32 represents exactly, whose mean it rounds.
    np.testing.assert_allclose(actual.data, (11**2 + 32**2) / 2, rtol=1e-6)

  def test_trains_with_mean_couplings(self):
    # As above, scoring `b` of the mean-coupled model, which is 1 and 3.5
    # after one and two steps, against zeros.
    hours = coordinates.TimeDelta(np.arange(3) * _HOUR)
    batch = cx.SizedAxis('batch', 1)
    ensemble = cx.SizedAxis('ensemble', 2)
    inputs = {'b': {'x': cx.field(np.zeros((1, 3), np.float32), batch, hours)}}
    evaluator = evaluators.Evaluator(
        metrics={'mse': deterministic_losses.MSE()},
        aggregators={
            'mse': aggregation.Aggregator(
                dims_to_reduce=('ensemble', 'batch'), weight_by=[], scale_by=[]
            )
        },
    )
    (agg_states,) = training.rollout_aggregations(
        _mean_coupled(('a', 'b')),
        inputs,
        {'data': _forcing(1.0)},
        cx.field(jax.random.split(jax.random.key(0), (1, 2)), batch, ensemble),
        [evaluators.NestedEvaluators({'b': evaluator})],
        {'b': {'x': cx.Scalar()}},
    )
    actual = agg_states['b']['mse'].mean_statistics()['SquaredError']['x']
    # 1 and 12.25 are exact in float32, as is their mean.
    np.testing.assert_allclose(actual.data, (1.0**2 + 3.5**2) / 2, rtol=1e-6)


if __name__ == '__main__':
  absltest.main()
