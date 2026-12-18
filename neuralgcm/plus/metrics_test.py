"""Tests for `metrics`."""

from unittest import mock

from absl.testing import absltest
from neuralgcm.plus import metrics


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
    saver.log_train(11, {'loss': 5.0, 'grad_norm': 6.0})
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
            mock.call({'loss': 5.0, 'grad_norm': 6.0}, step=11),
        ],
    )
    saver.finish()
    run.finish.assert_called_once_with()


if __name__ == '__main__':
  absltest.main()
