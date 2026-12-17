"""Additions to terrax that plus needs before terrax has them.

Each module holds what one pull request to terrax adds, and is deleted in
favor of the terrax module of the same name once that pull request is in the
terrax plus is built against. Nothing else belongs here.

The code is kept as close to the pull request's as the type checker allows, so
that replacing it changes no behavior. It therefore keeps terrax's
`isinstance` checks, and ignores type errors where terrax's own annotations
are wrong, rather than being refactored to the style of plus.
"""
