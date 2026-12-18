"""Tests of the checks of programs for collectives."""

from absl.testing import absltest
import jax
from neuralgcm.plus import per_device
import numpy as np


def _sharded_over_devices(fn) -> jax.stages.Wrapped:
  """Returns jitted `fn` run on each device's rows of its argument."""
  mesh = jax.sharding.Mesh(jax.devices(), ('batch',))
  spec = jax.sharding.PartitionSpec('batch')
  return jax.jit(per_device.shard_map(fn, mesh, spec, spec))


class CollectiveCountsTest(absltest.TestCase):

  def test_collective_counts(self):
    hlo = """
      %a = f32[8] all-gather(f32[2] %x), dimensions={0}
      %b = f32[2] all-reduce-start(f32[2] %y), to_apply=%sum
      %c = f32[2] all-reduce-done(f32[2] %b)
      %d = f32[2] add(f32[2] %x, f32[2] %y)
      %e = f32[4] ragged-all-to-all(%x, %o, %i, %s, %i, %s), channel_id=1
      %f = (f32[2], u32[], token[]) send(f32[2] %x, token[] %t), channel_id=2
      %g = token[] send-done(%f), channel_id=2
      %h = (f32[2], u32[], token[]) recv(token[] %t), channel_id=3
      %i = (f32[2], token[]) recv-done(%h), channel_id=3
      %j = (f32[2], u32[], token[]) send(%x, %t), channel_id=4, is_host_transfer=true
    """
    counts = per_device.collective_counts(hlo)
    self.assertEqual(
        {op: n for op, n in counts.items() if n},
        {
            'all-gather': 1,
            'all-reduce': 1,
            'ragged-all-to-all': 1,
            'send': 1,
            'recv': 1,
        },
    )

  def test_collective_sources(self):
    hlo = """
      %a = f32[8] all-gather(f32[2] %x), dimensions={0}, metadata={op_name="jit(f)/scan/all_gather" source_file="/a/model.py" source_line=12}
      %b = f32[2] all-reduce-start(f32[2] %y), to_apply=%sum
      %c = f32[2] all-reduce-done(f32[2] %b)
      %d = f32[2] add(f32[2] %x, f32[2] %y), metadata={op_name="jit(f)/add"}
      %e = f32[8] all-gather(f32[2] %y), dimensions={0}
    """
    self.assertEqual(
        per_device.collective_sources(hlo),
        [
            'all-gather: jit(f)/scan/all_gather at /a/model.py:12',
            'all-reduce: no op_name',
            'all-gather: no op_name',
        ],
    )
    self.assertLen(per_device.collective_sources(hlo, limit=1), 1)


class CompileWithoutCollectivesTest(absltest.TestCase):

  def test_program_with_psum_raises(self):
    fn = _sharded_over_devices(lambda x: x - jax.lax.psum(x, 'batch'))
    x = np.ones((jax.device_count(), 2), np.float32)
    with self.assertRaisesRegex(RuntimeError, 'all-reduce'):
      per_device.compile_without_collectives(fn, [x], 'A program')

  def test_program_of_each_device_compiles(self):
    fn = _sharded_over_devices(lambda x: 2 * x)
    x = np.ones((jax.device_count(), 2), np.float32)
    compiled = per_device.compile_without_collectives(fn, [x], 'A program')
    np.testing.assert_array_equal(compiled(x), 2 * x)


if __name__ == '__main__':
  absltest.main()
