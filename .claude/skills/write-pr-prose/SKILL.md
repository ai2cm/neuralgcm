---
name: write-pr-prose
description: Write or amend the description of an existing PR, and its title only when the request explicitly asks for a title or the PR has none. Use whenever updating PR prose, including after pushing new commits to a branch with an open PR.
---

1. Unless you have already read the PR's discussion and its whole diff from its base branch in this session, run `.claude/skills/write-pr-prose/gather_pr_context.sh [<pr-number>]` from the repository root (defaults to the current branch's PR; pass the number when the request names a PR other than the checked-out branch's). It prints the existing title and description, the PR discussion (issue comments, reviews, and inline review comments), and the full diff from the PR's base branch — so a stacked PR is described against its own base, not main. The script requires an existing PR. If it exits with an error, report the failure instead of writing prose. Read all of it: the existing prose and the comments often carry intent the diff alone does not, and the title and description must reflect the whole change from the PR's base, not just the recent commits.
2. Write the description following the structure below and `.github/pull_request_template.md`. Keep the template's checklist lines rather than deleting them: tick only items actually done, and leave inapplicable items unchecked with a brief in-place reason.
3. Leave the existing title alone unless the request explicitly asks for a title or the PR has none. "Explicitly asks" means the request names the title: "retitle", "change the title", "the title should be ...", or supplies title wording. Requests to update, amend, rewrite or shorten the description, or to "update the PR" after new commits, are not requests to change the title, even when the description changes substantially. Reviewers track a PR by its title, so renaming it mid-review is churn, not an improvement.
4. Apply with `gh pr edit <number> --body-file <file>`, adding `--title` only in the cases above.

When writing the prose, your goal is primarily to convey the purpose, scope, and impact of the PR clearly and concisely, so that reviewers can quickly understand why the change exists and where their attention is needed. Your goal is not to maximize information content. Adding unimportant details or giving insufficient breathing room to the important points can make it hard for a reviewer, who may not have your context surrounding the PR, to understand the description correctly. The PR description should also serve as a standalone descriptor of the PR which could be merged in a commit message - process discussion should be put in comments on the PR instead (which you may do as needed).

## Structure of a description

A reviewer with limited time should be able to tell from the top of the description why the PR exists and where their attention is needed.

Write the sections below in this order. Start each one with its label on a line of its own, written as plain text with a colon like the template's `Changes:`, so a reviewer can find a section without inferring where it starts. Leave out the sections marked as conditional, label included, when they have nothing to say.

- **Motivation:** a few plain sentences on the problem: what could not be done, or went wrong, before this change, and who needs it. No symbol names are needed to follow it.
- **What the PR does:** a short paragraph on the behavior after the change, including what stays the same for existing users (defaults, configs and checkpoints that still work).
- **Where to look:** the few places that need a reviewer's judgment, such as new physics or numerics, a design choice with alternatives, or a compatibility rule, and which parts are mechanical. If the diff shows changes that belong to another PR, as when a branch merges one that its base does not contain, do not describe them as this PR's; say which files those are in a PR comment.
- **Changes:** the template's bullets, one per symbol or script, grouping related symbols.
- **Not verified:** (conditional) behavior the change relies on that was not run or checked, such as a code path no test exercises or a job that was not run end to end.
- **Follow-on work:** (conditional) work this PR leaves for a later one.
- The template's checklist, which takes no label.

Keep it short. A long description hides what matters: detail that only helps someone reading the code belongs in docstrings and comments, and a statement the reader does not need to review the change can be left out.
