# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Configure FLAGS with default values for absltest."""
import signal
import sys

from absl import flags
import chex
import pytest


chex.set_n_cpu_devices(8)

# With --enforce-fast-timeout (set in CI), tests not marked slow fail if they
# run longer than this. On CI's 2-core runners the slowest unmarked tests take
# under 25 s. It is off by default because wall-clock time on a loaded
# workstation can be several times CI's, which would make the limit flaky.
FAST_TEST_TIMEOUT_SECONDS = 60


def pytest_addoption(parser):
  parser.addoption(
      '--enforce-fast-timeout',
      action='store_true',
      default=False,
      help=(
          'Fail tests not marked slow that take over'
          f' {FAST_TEST_TIMEOUT_SECONDS} s.'
      ),
  )


def pytest_configure(config):
  config.addinivalue_line(
      'markers',
      f'slow: tests that take over {FAST_TEST_TIMEOUT_SECONDS} s on CI, which'
      ' fail there unless marked; deselect with -m "not slow"',
  )


class FastTestTimeoutError(Exception):
  pass


def _raise_timeout(signum, frame):
  del signum, frame  # unused
  raise FastTestTimeoutError(
      f'test took over {FAST_TEST_TIMEOUT_SECONDS} s; speed it up or mark it'
      ' @pytest.mark.slow'
  )


@pytest.fixture(autouse=True)
def enforce_fast_test_timeout(request):
  """Fails tests not marked slow that run past FAST_TEST_TIMEOUT_SECONDS."""
  config = request.config
  if (
      not config.getoption('--enforce-fast-timeout')
      or request.node.get_closest_marker('slow') is not None
      or config.getoption('usepdb')
  ):
    yield
    return
  previous_handler = signal.signal(signal.SIGALRM, _raise_timeout)
  signal.alarm(FAST_TEST_TIMEOUT_SECONDS)
  try:
    yield
  finally:
    signal.alarm(0)
    signal.signal(signal.SIGALRM, previous_handler)


@pytest.fixture(scope='session', autouse=True)
def parse_flags():
  # Only pass the first item, because pytest flags shouldn't be parsed as absl
  # flags.
  flags.FLAGS(sys.argv[:1])
