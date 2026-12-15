# CLAUDE.md

This is Ai2's fork of NeuralGCM; `ai2/README.md` describes the fork's setup.

`GLOSSARY.md` defines terms with a specific meaning here, such as feature,
prognostics and dynamic input. Use those meanings in code, docstrings and PR
descriptions, and add a term there when introducing one that a reader new to
NeuralGCM would not know.

### Committing

When committing changes, do not include Co-Authored-By: Claude in the commit message. This is because Claude bears no accountability or responsibility for the changes, the user is the sole author accountable.

When committing to a branch that has an open PR, check whether the PR description needs to be updated to reflect the changes; update it so it still follows "PR description template".

### PR description template

When making PRs, use the template in .github/pull_request_template.md.

The PR description becomes the squash-and-merge commit message, so keep it self-contained and describe the final state of the change from main. PR-process information, such as stacking/rebase notes, review responses and commit-by-commit narratives, belongs in PR comments, not the description.

### Code style

These rules apply to new code. Existing code, including upstream NeuralGCM code that uses inheritance and abstract base classes, does not need to be changed to follow them.

- isinstance checks and type: ignore statements are a sign that types should be refactored, when adding them you must justify the decision. Prefer polymorphism over type-checking.
- Inheritance should be avoided in favor of composition, even if existing code uses inheritance.
- Methods defined on a class with at least one in-repo subclass must be `@abstractmethod` or `@final`. Exception: `__init__` on `nnx.Module` subclasses.
- In-repo inheritance must be at most 1 level deep, ignoring purely-abstract classes (those whose methods are all `@abstractmethod`).
- Before writing a new transform, module or utility, check whether one already exists in `neuralgcm/` or the packages under `external/`. Use it when it fits the purpose, even if that means reading into a dependency or configuring it differently (e.g. an existing standardization with its mean set to zero, rather than a new scaling class). Write our own version only when it is a real improvement on the existing pattern.

### Config design

- Validate in `__post_init__`, not at runtime.
- Defaults live only on YAML-facing config dataclasses (and launch flags). A parameter of an internal object or function that the config layer always supplies must be required, so there is a single default; tests pass the value explicitly, through a helper when repeated (3+ instances).
- Trained checkpoint loading backwards compatibility for inference is critical, but can be broken for training; use deprecation warnings for config removal. Ask user if unsure.

### Testing

- Create helpers for repeated test setup (threshold: 3+ instances).
- Prefer explicit helpers over pytest fixtures or `setUp`/`setUpClass` state; use those only when sharing scope across tests is valuable.
- When fixing a bug, add a failing test first.
- Prefer tests that cover user-story-level behavior over tests that lock down subjective API details.
- Test expected behavior, not the current state of the code. Derive expected values independently of the code under test (by hand, from a known property or invariant, or from a reference implementation), rather than copying whatever the code outputs today.
- Only use numeric thresholds and tolerances you can defend independently of the current implementation, e.g. from floating-point precision or a known error bound. A threshold that a correct change in behavior could break should not be used.
- Tests must not be flaky. Seed random number generators, and where results still vary between runs (e.g. nondeterministic GPU kernels), set tolerances so the test effectively always passes, with margin based on the source of variation rather than tuned to spread observed in a few runs.
- Don't rewrite or copy production classes or functions in test code; use the real ones. A copy can drift from the code it mirrors, and the test then checks the copy instead of the code.

### Pre-review

When opening a PR, have an independent agent run a pre-review to catch potential issues and make the PR easier for reviewers to assess.

### Review comment conventions

One guide our team finds helpful is [Conventional Comments](https://conventionalcomments.org/).
Reviewers label comments to indicate priority:
- **Issue**: Must be addressed before merge.
- **Suggestion (optional)**: Worth considering but non-blocking.
- **Question**: Seeking clarification; may or may not require changes.
- **nit**: Minor style preference; does not require re-review.

### Branch naming

When making new branches, use the naming convention:
`<type>/<short-description>`, where `<type>` is one of:
- feature: Any new functionality in the repository including workflows and scripts but not including configurations. Should be the "default" type if it's unclear which to use.
- refactor: No changes to features or configurations, just code restructuring or simplification.
- fix: Bug fixes.
- exp: Branch used for running experiments that is likely not intended to merge with mainline code. Functionality changes in these branches should first be PR'd using a feature branch.
- config: Changes to baseline and experimental model or training configurations.
- scripts: Changes isolated to a single script or a single directory under ai2/scripts/, and subject to less rigorous review than changes to core code.
- docs: Documentation changes only.
