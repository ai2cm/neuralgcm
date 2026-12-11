# Glossary

Terms used across NeuralGCM and its dependencies (coordax, terrax, dinosaur)
that have a specific meaning here. Code names are given where a term maps to
one class or module.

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
temperature. They reach modules as dynamic inputs.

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

**Ocean mesh** (`neuralgcm.ocean.coordinates`): the unstructured triangular
mesh an ocean model such as FESOM runs on. Scalars such as temperature are on
the **nodes**, the triangles' vertices; the velocity is on the **elements**,
the triangles. Vertically, layer values are on levels and values between
layers, such as the vertical velocity, on interfaces. Not to be confused with
nodal values, which are on a longitude-latitude grid.

**Sim units** (`terrax.core.units.SimUnits`): the nondimensional units the
model computes in. By default lengths are in Earth radii and times in units of
1/(2Ω), with Ω Earth's angular velocity.

**Orography**: surface height. Kept as a nodal field for features
(`terrax.core.orographies.Orography`) and as modal coefficients for the
dynamical core (`ModalOrography`).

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
module produces one and holds its current sample as a simulation variable.

## Data and observation

**Observation operator** (`terrax.core.observation_operators`): maps model
state to the variables and coordinates of a dataset, such as ERA5 on pressure
levels, so the model can be compared with that data.

**Assimilation** (in initialization): building the initial prognostics from a
dataset by interpolation, optionally with a learned correction. Unlike data
assimilation, it does not combine data with a prior forecast.
