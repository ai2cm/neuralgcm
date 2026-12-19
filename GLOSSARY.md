# Glossary

Terms used across NeuralGCM and its dependencies (coordax, terrax, dinosaur,
fesom-jax) that have a specific meaning here. Code names are given where a term
maps to one class or module.

This file holds only jargon that would otherwise be unclear to a reader of the
code. It is not an index of the concepts in the code: a term whose name, or the
docstring of the class it names, already says what it is does not belong here.

## Model state

**Prognostics** (prognostic variables): the variables a model steps forward in
time.

**Tracers**: prognostic variables carried by the flow, such as specific
humidity and cloud water and ice. They affect the dynamical core only through
virtual temperature, and are listed by name, so the set differs between models.

**Diagnostics** (diagnostic variables): values computed from the model state
rather than stepped forward, such as precipitation.

**Tendency**: the time derivative of a prognostic variable.

**Forcings**: data a model reads but does not predict, such as sea surface
temperature. In terrax they reach modules as dynamic inputs; the plus model
instead slices them at the time of each call and passes the values to the
components that read them (see forcing read).

**Dynamic input** (`terrax.core.typing.DynamicInput`): a module variable set
from forcings before each call. It changes with time but is not model state.

**Simulation variable** (`terrax.core.typing.SimulationVariable`): module state
carried between steps, such as a random process's current sample.

**Constants**: module state fixed during a simulation, whether trained
(`nnx.Param`) or set from data before training, such as orography and
normalization statistics.

## Grids and units

**Nodal** and **modal**: values on a longitude-latitude grid of points (nodal),
or as coefficients of spherical harmonics (modal). The dynamical core works in
modal space; most learned components read nodal values.

**Spherical harmonic grid** (`ylm` grid): coordinates of modal values, set by a
truncation, the highest total wavenumber kept.

**Model levels**: the vertical coordinate of prognostics: sigma levels
(fractions of surface pressure) or hybrid levels (a blend of pressure and
sigma).

**Sim units** (`terrax.core.units.SimUnits`): the nondimensional units the
model computes in. By default lengths are in Earth radii and times in units of
1/(2Ω), with Ω Earth's angular velocity.

**Orography**: surface height. Kept as a nodal field for features
(`terrax.core.orographies.Orography`) and as modal coefficients for the
dynamical core (`ModalOrography`).

**pi mesh**: FESOM2's small, coarse global ocean mesh (3,140 surface nodes),
shipped inside fesom-jax so that tests can run without downloading data.
"pi" is the mesh's name, not the number.

## Model structure

**Dynamical core** (dycore): the numerical solver of the primitive equations,
from dinosaur.

**Stepper** (`neuralgcm.ocean.stepper.OceanStepper`): a model's physics with no
state of its own. It starts a state from the model's inputs (a **cold start**,
with no history of earlier steps) and steps it under a forcing, an **interval**
of steps per advance; the model holds the state between advances.

**Learned physics**: a learned component that predicts tendencies of processes
the dynamical core does not resolve, such as radiation, convection and clouds.

**Modal filter**: an exponential damping of the highest wavenumbers, applied
after a step to keep it numerically stable.

**Transform** (`terrax.core.transforms`): a module mapping a dictionary of
named fields (`terrax.core.typing.Fields`) to another. Most pieces of a model
are transforms.

**Feature**: one group of fields that a learned component's network reads,
such as cosine and sine of latitude, orography or an embedding
(`terrax.core.feature_transforms`).

**Embedding**: a feature computed by a network of its own, trained with the
component that reads it.

**Column network**: the network of a learned component. It maps the features
of one grid column to outputs, with the same weights at every grid point, so
grid points are coupled only through its features. terrax builds these as
towers (`terrax.core.towers.ForwardTower`).

**Normalization** (`terrax.core.normalizations.StreamNorm`): scaling of
features to zero mean and unit variance, by statistics accumulated over
training data.

**Random process**: random fields that evolve in time, such as a Gaussian
random field, read by stochastic components. A `terrax.core.random_processes`
module produces one and holds its current sample as a simulation variable;
in the plus model a `RandomField` keeps no state, and the model state holds
the states of its random fields.

## Data and observation

**Observation operator** (`terrax.core.observation_operators`): maps model
state to the variables and coordinates of a dataset, such as ERA5 on pressure
levels, so the model can be compared with that data.

**Assimilation** (in initialization): building the initial prognostics from a
dataset by interpolation, optionally with a learned correction. Unlike data
assimilation, it does not combine data with a prior forecast.

## neuralgcm/plus

Terms of the YAML configuration frontend in `neuralgcm/plus`.

**Config**: a dataclass read from YAML that builds one part of a model, such
as `DycoreConfig`. Values that follow from other options, such as the
nodal grid of a spectral truncation, are derived when the model is built
rather than configured.

**Model grid** and **dycore grid** (`ModelGrids`): the model grid holds the
prognostics, and learned components and observation operators run on it. The
dynamical core may integrate on a separate, finer dycore grid, with state
mapped between the two. Both grids share the model levels.

**Model timestep**, **physics timestep** and **dycore timestep**
(`ModelTimesteps`): nested time intervals. One call of `Model.step` advances
one model timestep, made of aggregation intervals (`aggregate_every`) that are
in turn made of physics timesteps. Learned physics runs once per physics
timestep, and its tendencies are held fixed over the dycore steps within it.
Each interval must divide the one containing it exactly.

**Model state** (`ModelState`): everything a model needs to continue a run:
the prognostics, the states of its random fields and the diagnostic state of
its water budget. The model's modules hold only weights; `Model.initial_state`
creates the state and `Model.step` returns the next one. Code outside the
model passes everything but the prognostics from one step to the next without
reading it.

**Side inputs**: what a component reads besides the prognostics, passed to it
as arguments on every call: values of its forcing reads and samples of its
random fields, and for an observation operator also the diagnostics of the
state it observes. The model gathers them, so a component holds weights and
no simulation state.

**Forcing read** (`ForcingRead`): the forcing variables a component reads from
one dataset of forcings. The model slices the forcings at the time of each
call and passes the values to the components that declare the reads.

**Model units** (`ModelUnits`): sim units together with the physical units of
each variable entering or leaving the model. Datasets and queries whose keys
start with `nondim_` are in sim units instead.

**Model data** (`ModelData`): values read from data files that a model is
built from: orography, the land/sea mask and scale tables. An inference
checkpoint holds them, so that loading the model needs no data files.

**Training checkpoint** (`neuralgcm.plus.checkpointing`): what a training run
needs to continue: the parameters being optimized, the moving average of them,
the optimizer state and the normalization statistics, as named items, with a
record of the model config. Reading one also needs the model data files, which
it does not hold. A run keeps them in `train_checkpoints/<step>` of its
experiment directory.

**Inference checkpoint** (`inference_checkpoint`): what is needed to run a
trained model, and nothing else: its config, its constants (the moving
average of its parameters, normalization statistics and the other constants)
and its model data. A model is built from one without any other file.
Training cannot resume from one. A run saves them in
`inference_checkpoints/<step>` of its experiment directory.

**Best checkpoint** (`checkpoints.best` in a training config): the training
and inference checkpoints of the step whose evaluation gave the best value so
far of a metric, kept for each named criterion in `best/<name>` of the
experiment directory and replaced whenever an evaluation does better. Unlike
the checkpoints saved every so many steps, which are kept by their step,
these are kept by their metric. The metric must be one of a configured
evaluation (`evals`), whose rollout is fixed, so best values are compared over
the whole run; the loss evaluation's metrics, whose rollouts are those of the
current stage, are not allowed. An evaluation with `loss: true` records the
training loss of its own rollouts (`<name>.loss.total`), which can be used
instead, like a validation loss. To choose by a stage's lead time, configure an
evaluation with that stage's rollout.

**Warm start** (`init_from` in a training config, terrax's
`InitialCheckpoint`): starting a new training run from a training checkpoint
of another run, named by its path, rather than from initial parameters.
Unlike resuming, the new
run saves its checkpoints in its own experiment directory; it may continue
the other run's optimization at its step, or start at step 0 from its moving
average of parameters with a new optimizer state.

**Golden checkpoint**: a small inference checkpoint of each format version,
committed with digests of its model's constants and the outputs of a step of
its model when written, which tests load to check that old checkpoints still
load and give the same model.

**Scale table**: the physical scale of each output variable, a scalar or a
vertical profile, which maps network outputs of unit scale to physical values.

**Loss scale table**: a scale table of the factors targets and predictions
are multiplied by before their loss is taken, about the inverse of a typical
error of each variable. It is kept in the model data, with the checkpoint, as
a record of how the model was trained.

**Data key**: the name of one dataset of inputs, forcings or targets, such as
`era5:pressure`. Model inputs and queries, observation operators and the
datasets of a training config are keyed by it.

**Training stage** (`StageConfig`): a number of optimizer steps on rollouts of
one length. Training runs its stages in order, usually with longer rollouts in
later stages.

**Rematerialization** (remat, `training.RematConfig`): computing the
intermediate values of a part of a rollout again in the backward pass, rather
than keeping them in memory from the forward pass. It trades computation for
memory, so that longer rollouts fit on a device.

**Selector**: YAML that chooses one of several config types by name, as in
`{type: epd, config: {hidden_size: 384}}`, where `config` holds that type's
options. Each kind of config has a `registry.Registry` of its types.

**Feature names**: a model declares each feature once, by name, under
`features:`, and each learned component lists the names of the features it
reads. A feature read by several components is one module, so its parameters
are shared.

**Learned component**: a part of a model with a column network that reads
features: learned physics, assimilation corrections and the learned
corrections of observation operators.

**Random field** (`random_fields` in a model config): a Gaussian process in
space and time, the model's source of stochasticity, declared once by name
and read by the learned components that list it. Components read a sample,
the field's values on the model grid; a field read by several components
gives all of them the same sample.
