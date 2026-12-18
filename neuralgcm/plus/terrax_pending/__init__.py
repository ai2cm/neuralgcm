"""Additions to terrax that plus needs before terrax has them.

Each module holds the part plus uses of what one pull request to terrax adds,
and is deleted in favor of the terrax module of the same name once that pull
request is in the terrax plus is built against. Each pull request gives a
terrax module that holds state a stateless parent class, or stateless
functions beside it, whose state the caller holds; only that stateless part
is here. Nothing else belongs here.

`random_processes` adapts rather than copies: its class is built from a terrax
field instead of from the pull request's constructor arguments. Build it with
`with_range_of_scales` only, which is the constructor the terrax class shares.

Modules import private helpers of terrax rather than copying them:
`terrax.core.diagnostics._check_and_get_periods`, `_get_timedelta` and
`_update_clock`, and `terrax.core.random_processes._advance_prng_key`.

The code is kept as close to the pull request's as the type checker allows, so
that replacing it changes no behavior of the methods that take and return
state. It therefore keeps terrax's
`isinstance` checks, and ignores type errors where terrax's own annotations
are wrong, rather than being refactored to the style of plus.
"""
