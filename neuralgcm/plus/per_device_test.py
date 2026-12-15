"""Tests of the checks of programs for collectives."""

from absl.testing import absltest
from neuralgcm.plus import per_device


class CollectiveCountsTest(absltest.TestCase):

  def test_collective_counts(self):
    hlo = """
      %a = f32[8] all-gather(f32[2] %x), dimensions={0}
      %b = f32[2] all-reduce-start(f32[2] %y), to_apply=%sum
      %c = f32[2] all-reduce-done(f32[2] %b)
      %d = f32[2] add(f32[2] %x, f32[2] %y)
    """
    counts = per_device.collective_counts(hlo)
    self.assertEqual(counts['all-gather'], 1)
    self.assertEqual(counts['all-reduce'], 1)
    self.assertEqual(sum(counts.values()), 2)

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


if __name__ == '__main__':
  absltest.main()
