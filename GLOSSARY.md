# Glossary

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
one model timestep. Learned physics runs once per physics timestep, and its
tendencies are held fixed over the dycore steps within it. Each interval must
divide the one containing it exactly.

**Model state** (`ModelState`): everything a model needs to continue a run:
the prognostics and the model context.

**Model context** (`ModelContext`): the part of the model state besides the
prognostics, such as random process samples and diagnostic accumulators.
Code outside the model passes it from one step to the next without reading
it.

**NNX adapter** (`NnxAdapter`): a wrapper that moves a stateful nnx module's
simulation variables into an explicit context, passed in and returned by each
call, so a model step is a function of its state.

**Physics step** (`PhysicsStep`): one evaluation of learned physics, then the
dynamical core integrating over one physics timestep with those tendencies
held fixed, then the tendency diagnostics.

**Tendency diagnostic**: a diagnostic computed from the tendencies of a
physics step rather than from the state.

**Model units** (`ModelUnits`): sim units together with the physical units of
each variable entering or leaving the model. Datasets and queries whose keys
start with `nondim_` are in sim units instead.

**Shared values**: values one component computes and others read, such as
samples of shared random processes and tendency diagnostics. Components
wrapped by separate NNX adapters cannot share state, so the model passes
these values to them with the forcings.

**Model data** (`ModelData`): values read from data files that a model is
built from: orography, the land/sea mask and scale tables. They can be saved
with a checkpoint so that loading the model needs no data files.

**Scale table**: the physical scale of each output variable, a scalar or a
vertical profile, which maps network outputs of unit scale to physical values.

**Selector**: YAML that chooses one of several config types by name, as in
`{type: epd, config: {hidden_size: 384}}`, where `config` holds that type's
options. Each kind of config has a `registry.Registry` of its types.

**Feature names**: a model declares each feature once, by name, under
`features:`, and each learned component lists the names of the features it
reads. A feature read by several components is one module, so its parameters
are shared.

**Feature parts** (`FeatureParts`): what a model's features are built from:
grids, model data, units, and modules that several features share, such as
the land/sea mask, each built once.

**Learned component**: a part of a model with a column network that reads
features: learned physics, assimilation corrections and the learned
corrections of observation operators.

**Assimilation correction**: a learned correction of the state that
assimilation derives from data on pressure levels, applied before that state
becomes the initial prognostics.

**Shared randomness** (`shared_randomness` in a model config): random
processes declared once for a model and read as features by several
components, each under its key. A component's own `randomness` holds random
fields that only it reads.
