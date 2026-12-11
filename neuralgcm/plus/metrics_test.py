"""Tests for `metrics`."""

from unittest import mock

from absl.testing import absltest
from neuralgcm.plus import metrics


class MergedTest(absltest.TestCase):

  def test_merges_values_and_sums_durations(self):
    first = metrics.OnlineEvalMetrics(
        train={'loss.total': 1.0},
        eval={'loss.total': 2.0},
        eval_ema={'loss.total': 3.0},
        seconds_per_evaluation=1.5,
    )
    second = metrics.OnlineEvalMetrics(
        train={'eval.a/t': 4.0},
        eval={'eval.a/t': 5.0},
        eval_ema={'eval.a/t': 6.0},
        seconds_per_evaluation=2.0,
        seconds_per_train_step=0.25,
    )
    result = metrics.merged([first, second])
    self.assertEqual(result.train, {'loss.total': 1.0, 'eval.a/t': 4.0})
    self.assertEqual(result.eval, {'loss.total': 2.0, 'eval.a/t': 5.0})
    self.assertEqual(result.eval_ema, {'loss.total': 3.0, 'eval.a/t': 6.0})
    self.assertEqual(result.seconds_per_evaluation, 3.5)
    self.assertEqual(result.seconds_per_train_step, 0.25)

  def test_same_keys_raise(self):
    values = metrics.OnlineEvalMetrics(eval={'loss.total': 1.0})
    with self.assertRaisesRegex(ValueError, 'both record'):
      metrics.merged([values, values])


class SummedTest(absltest.TestCase):

  def test_no_aggregations_raise(self):
    with self.assertRaisesRegex(ValueError, 'no aggregations'):
      metrics.summed([])


class WandbMetricsSaverTest(absltest.TestCase):

  def test_logs_values_by_split(self):
    run = mock.Mock()
    saver = metrics.WandbMetricsSaver(run)
    saver.save(
        10,
        metrics.OnlineEvalMetrics(
            train={'loss.total': 1.0},
            eval={'loss.total': 2.0},
            eval_ema={'loss.total': 3.0},
            seconds_per_evaluation=4.0,
        ),
    )
    saver.log_loss(11, 5.0)
    self.assertEqual(
        run.log.call_args_list,
        [
            mock.call(
                {
                    'train/loss.total': 1.0,
                    'eval/loss.total': 2.0,
                    'eval_ema/loss.total': 3.0,
                    'seconds_per_evaluation': 4.0,
                },
                step=10,
            ),
            mock.call({'loss': 5.0}, step=11),
        ],
    )


if __name__ == '__main__':
  absltest.main()
