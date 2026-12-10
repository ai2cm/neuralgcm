# Glossary

Terms used across NeuralGCM and its dependencies (coordax, terrax, dinosaur)
that have a specific meaning here. Code names are given where a term maps to
one class or module.

## Model state

**Prognostics** (prognostic variables): the variables a model steps forward in
time, from which every step starts. In the hybrid atmosphere model these are
divergence, vorticity, temperature and tracers on model levels, plus the log of
surface pressure, held as spherical harmonic coefficients.

**Tracers**: prognostic variables carried by the flow, such as specific humidity
and cloud water and ice. They are listed by name, so the set differs between
models.

**Diagnostics** (diagnostic variables): values computed from prognostics or
during a step, never stepped forward themselves, such as precipitation. A
`terrax.core.typing.Diagnostic` variable holds one inside a module.

**Tendency**: a time derivative of prognostics. Learned physics predicts
tendencies, which a time integrator adds to the dynamical core's.

**Forcings**: data the model reads but does not predict, such as sea surface
temperature and sea ice cover. Forcings are grouped into datasets by data key
(such as `era5:ocean_surface`) and reach modules as dynamic inputs.

**Dynamic input**: a value set on a module from forcings before each call, so
it changes with time but is not model state. Held in
`terrax.core.typing.DynamicInput` variables, set by a
`terrax.core.dynamic_io.DynamicInputModule`.

**Simulation variable**: module state that evolves during a simulation and must
be carried between steps, such as a random process's current sample.
`terrax.core.typing.SimulationVariable`.

**Constants**: module state fixed during a simulation, whether trained
(`nnx.Param`) or set from data before training (orography, land/sea mask,
normalization statistics).

## Grids and units

**Nodal** and **modal**: values on a longitude-latitude grid of points (nodal),
or as coefficients of spherical harmonics (modal). The dynamical core works in
modal space; most learned components read nodal values.

**Spherical harmonic grid** (`ylm` grid): coordinates of modal values, set by a
truncation, the highest total wavenumber kept (T31 keeps 31).

**Model levels**: the vertical coordinate of prognostics. Sigma levels are
fractions of surface pressure; hybrid levels blend pressure and sigma
coordinates. Data on pressure levels is interpolated to and from model levels.

**Sim units** (`terrax.core.units.SimUnits`): the nondimensional units the
model computes in. By default lengths are in Earth radii and times in units of
1/(2Ω), with Ω Earth's angular velocity. Data is converted to sim units on the
way in and back on the way out.

**Orography**: surface height. Kept as a nodal field for features
(`terrax.core.orographies.Orography`) and as modal coefficients for the
dynamical core (`ModalOrography`), optionally with a learned correction.

## Model structure

**Dynamical core** (dycore): the numerical solver of the primitive equations
(winds, temperature and mass on a rotating sphere), from dinosaur. It runs
several substeps per physics timestep.

**Learned physics**: a neural network that predicts tendencies for processes
the dynamical core does not resolve, such as radiation, convection and
clouds, applied once per physics timestep.

**Modal filter**: an exponential damping of the highest wavenumbers, applied
after a step to keep it numerically stable.

**Transform** (`terrax.core.transforms`): a module mapping a dictionary of
fields to a dictionary of fields. Most pieces of a model are transforms, and
`Sequential` chains them.

**Feature**: one group of fields a learned component feeds its network, computed
by a transform from the component's inputs, forcings or constants. Examples
are cosine and sine of latitude, incoming solar radiation, orography and its
gradients, the land/sea mask, and embeddings. A feature may have parameters
of its own (learned fields, embeddings). `terrax.core.feature_transforms`
holds terrax's features.

**Embedding**: a feature computed by a network of its own, such as a CNN over
each column's prognostics, trained with the component that reads it.

**Column network**: the network of a learned component. It maps the stacked
features of one grid column to outputs, and is applied with the same weights
at every horizontal grid point, so grid points are coupled only through the
features it reads. terrax builds these as towers
(`terrax.core.towers.ForwardTower`).

**Normalization** (`terrax.core.normalizations.StreamNorm`): scaling of
features to zero mean and unit variance by statistics accumulated by streaming
over training data, rather than set from fixed values.

**Random process** (`terrax.core.random_processes`): a module producing random
fields that evolve in time, such as a Gaussian random field
(`GaussianRandomField`), read by stochastic components. Its current sample is
a simulation variable.

## Data and observation

**Observation operator** (`terrax.core.observation_operators`): maps model
state to the variables and coordinates of a dataset, such as ERA5 on pressure
levels, so the model can be compared with that data. It may hold a learned
correction.

**Observation**: the output of an observation operator, in a dataset's
variables and units.

**Assimilation** (in initialization): building the initial prognostics from a
dataset, optionally with a learned correction to what simple interpolation
gives.

**Rollout**: running a model forward for many steps, as in training on
multi-step losses or in inference.
