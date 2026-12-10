# Glossary

## neuralgcm/plus

Terms of the YAML configuration frontend in `neuralgcm/plus`.

**Config**: a dataclass read from YAML that builds one part of a model, such
as `DycoreConfig`. Its fields are the options a user sets. Values that follow
from other options, such as the nodal grid of a spectral truncation, are
derived when the model is built rather than configured.

**Model grid** and **dycore grid** (`ModelGrids`): the model grid holds the
prognostics, and learned components and observation operators run on it. The
dynamical core may integrate on a separate, finer dycore grid, with state
mapped between the two. Both grids share the model levels.

**Model timestep**, **physics timestep** and **dycore timestep**
(`ModelTimesteps`): nested time intervals. One call of `Model.step` advances
one model timestep. Learned physics runs once per physics timestep, and its
tendencies are held fixed over the dycore steps within it. Each interval must
divide the one containing it exactly.
