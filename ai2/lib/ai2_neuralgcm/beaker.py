"""The beaker job a wandb run runs in, recorded on the run as ai2cm/ace does.

A run started in a beaker job is given its experiment's page as its notes
(`run_notes`) and the job's identifiers (`ENVIRONMENT_VARIABLES`) as its
`environment` config (`environment`), so its wandb page links to the job that
ran it. Beaker keeps an experiment's id across the retries of a preempted job,
so a run resumed by a retry keeps the same page in its notes.
"""

from collections.abc import Mapping
import os

from absl import logging
import wandb

# the variables beaker sets in a job that identify it and its machine
ENVIRONMENT_VARIABLES = (
    'BEAKER_EXPERIMENT_ID',
    'BEAKER_JOB_ID',
    'BEAKER_WORKLOAD_ID',
    'BEAKER_NODE_HOSTNAME',
)
# the page of beaker experiment EXPERIMENT_ID is EXPERIMENT_URL + EXPERIMENT_ID
EXPERIMENT_URL = 'https://beaker.org/ex/'


def environment(
    environ: Mapping[str, str] = os.environ,
) -> dict[str, str]:
  """Those of `ENVIRONMENT_VARIABLES` that `environ` sets, with their values.

  Empty outside a beaker job.
  """
  return {
      name: environ[name] for name in ENVIRONMENT_VARIABLES if name in environ
  }


def experiment_url(environ: Mapping[str, str] = os.environ) -> str | None:
  """The page of the beaker experiment `environ` runs in; None outside one."""
  experiment_id = environ.get('BEAKER_EXPERIMENT_ID')
  return EXPERIMENT_URL + experiment_id if experiment_id else None


def _is_beaker_record(notes: str) -> bool:
  """Whether every line of `notes` is a beaker experiment's page."""
  lines = [line.strip() for line in notes.splitlines() if line.strip()]
  return all(line.startswith(EXPERIMENT_URL) for line in lines)


def run_notes(notes: str | None, url: str | None) -> str | None:
  """The notes of a run that had `notes`, (re)started in experiment `url`.

  Args:
    notes: the run's notes: wandb's `WANDB_NOTES` on a new run, or the notes a
      resumed run already has; None or empty if it has none.
    url: the page of the beaker experiment the run is started or resumed in
      (`experiment_url`), or None outside beaker.

  Returns:
    `url` if the run has no notes. If its notes are beaker experiments' pages
    only, as this function writes them, those pages with `url` added on a line
    of its own if it is not among them, so a run resumed in a new experiment
    lists every experiment it ran in. Otherwise, as outside beaker, `notes`
    unchanged: notes written by hand are kept.
  """
  if url is None:
    return notes
  if not notes:
    return url
  if not _is_beaker_record(notes):
    return notes
  pages = [line.strip() for line in notes.splitlines() if line.strip()]
  return '\n'.join(pages if url in pages else pages + [url])


def record_job(run: wandb.Run, environ: Mapping[str, str] = os.environ) -> None:
  """Gives `run` the notes `run_notes` makes of its own in `environ`'s job.

  Call it once `run` has started: a resumed run then holds the notes it was
  given before, which wandb would overwrite if `wandb.init` were given notes.
  """
  url = experiment_url(environ)
  notes = run_notes(run.notes, url)
  if notes != run.notes:
    run.notes = notes
  elif url is not None and url not in (notes or ''):
    logging.warning(
        'kept the notes of wandb run %s, which are not beaker pages, rather'
        ' than give it the page of experiment %s',
        run.id,
        url,
    )
