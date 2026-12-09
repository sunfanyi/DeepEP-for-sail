---
name: commit
description: Generate standardized commit messages, create DCO-signed commits, and submit DeepEP-for-sail changes through GitHub issues and pull requests. Use when the user requests a commit, commit-message drafting, a pull request, a draft PR, or a GitHub issue.
tags: [git, commit, review, github]
---

Help the user complete the code submission and review workflow on GitHub:
1. Generate a commit message that follows the repository's contribution guidelines.
2. Create a commit with a DCO sign-off.
3. Push a personal development branch, then open or update a pull request against the base branch, normally `main`.

This repository accepts contributions through GitHub Issues and pull requests only. There is no internal task-ID system; do not use `refs/for` or `refs/drafts` push targets.

The submission flow is: create a personal development branch from an up-to-date base branch (normally `main`), commit, push the branch to `origin`, and open a pull request targeting that base branch. Default to `main`, but honor an explicitly selected target such as a release or maintenance branch.

## Commit Message Format

```text
<type>: <Subject>

<Body: problem, solution, and relevant limitations>

Refs #<issue-number>
Signed-off-by: <Your Name> <your@email.com>
```

Example:

```text
fix: validate dispatch buffer capacity

- reject insufficient capacity before launching communication
- preserve the existing receive layout and handle contract

Refs #123
Signed-off-by: Your Name <your@email.com>
```

### Format Requirements
- Start the title with a recommended type prefix: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, or `chore`.
- Use a nonempty imperative title, preferably within 50 characters, and leave the second line blank.
- Explain the problem, the solution, and relevant limitations in one to three bullets or a short paragraph. Preserve proper nouns, acronyms, and code identifiers.
- Reference a real, relevant GitHub issue. Use `Refs #123` for related or partial work; use `Closes #123` or `Fixes #123` only when the pull request resolves it and intends closure. Cross-repository references such as `Refs owner/repo#123` are supported.
- Include an author-matching DCO sign-off. `git commit -s` adds it; at least one `Signed-off-by` line must exactly match the commit author's name and email, and GitHub noreply addresses are accepted when they match the author identity.
- Do not add an AI tool as a `Co-authored-by` or `Signed-off-by` identity. Disable automatic tool attribution and remove any tool trailer from existing messages; preserve human co-authors and sign-offs.
- For breaking changes, describe the impact and migration in the body.

### Commit Message Generation Guidelines

When analyzing `git diff`, generate the title and body as follows:

1. **Title**:
   - Keep it concise, preferably within 50 characters, and describe the core change with an imperative verb: Add / Fix / Refactor / Remove / Update / Validate / Simplify.
   - For DeepEP, name the affected area: communication, buffers, dispatch/combine, low-latency kernels, JIT/AOT, transport providers, quantization, or configuration.

2. **Body**:
   - Inspect the changed functions, classes, and methods to summarize the intent, not to restate the diff.
   - For bug fixes, explain the root cause and the correction.
   - For new features, explain the purpose, usage, and any API impact.
   - For performance work, state the measured effect and reference the full before/after evidence reported in the pull request.
   - State relevant limitations, unsupported configurations, and untested hardware-dependent paths.

3. **Choose a type**:
   - `feat`: new functionality, public API, or newly supported platform/transport.
   - `fix`: incorrect results, hangs, crashes, memory-safety defects, or build failures.
   - `perf`: measured optimization without a functional change.
   - `refactor`: restructuring without a behavior change.
   - `docs`, `test`, `chore`: documentation, tests, and build/tooling maintenance.

4. **Choose the issue reference**:
   - Every pull request must reference at least one open, relevant issue. Use `Refs` for related or partial work and `Closes`/`Fixes` only when the change resolves the issue.
   - When no relevant issue exists, open one before creating the pull request; do not omit the reference or invent an issue number.
   - Keep the reference in the pull request description outside HTML comments so it stays machine-readable.

### DCO Sign-off

All contributions require a Developer Certificate of Origin sign-off:

```bash
git config user.name
git config user.email
```

- If either value is unset or clearly wrong, ask the user before committing; do not invent an identity.
- Never add an AI tool name or mailbox to `Co-authored-by` or `Signed-off-by`, and remove tool attribution lines a client may insert automatically.
- Create new commits with `git commit -s`, which appends `Signed-off-by: <Your Name> <your@email.com>`.
- When amending, the existing message usually already contains the sign-off. Reuse it and only pass `-s` if the message lacks a matching trailer; never add a second, different sign-off.
- Verify the final message with `git log -1 --pretty=format:%B` before pushing.

## GitHub Issues and Pull Requests

### Opening an Issue

Open an issue before implementation for significant changes, new features, and public API, token-layout, transport-protocol, or supported-platform changes. Open a scoped issue for a small change when none exists, because every pull request links one. Search existing issues and pull requests first to avoid duplicating work.

Use the GitHub CLI when it is installed and authenticated:

```bash
gh issue create --title "<title>" --body-file <body-file>
```

Otherwise use the web UI at `https://github.com/<owner>/<repo>/issues/new` and describe the use case, proposed scope, affected hardware and backends, and expected validation. Record the issue number for the `Refs` trailer and the pull request body.

### Method 1: Push a Branch and Open a Pull Request in the Web UI

1. Push the personal development branch to `origin` and establish upstream tracking:
   ```bash
   git push --set-upstream origin <branch>
   ```
   A branch without upstream tracking also prints the command needed to establish it. After the push, git prints a "Create a pull request" URL; open it, or use `https://github.com/<owner>/<repo>/compare/<base>...<branch>?expand=1`.
2. Set the base branch, normally `main`; use the target the user selects when it is a different long-lived branch.
3. Set a clear, descriptive title. A type prefix is recommended but not required, and the commit-title length guidance does not apply here. Fill the body from the template below.
4. Mark the pull request as a draft for work in progress, and convert it to ready for review when validation is complete.

**Pull request body template**:

```markdown
## Problem
<what is broken or missing, with a reproducible trigger>

## Solution
<what the change does and why this approach>

## Limitations
<unsupported configurations, follow-up work, known tradeoffs>

## Validation
- <commands, configurations, hardware, and topology actually used>
- <hardware-dependent cases that were not run, and why>

## Performance
<before/after measurements on identical hardware and settings; performance changes only>

## Related Issues
Refs #123
```

### Method 2: GitHub CLI (optional)

Check availability first:

```bash
gh --version
gh auth status
```

If the CLI is installed and authenticated:

```bash
gh pr create --base <base-branch> --head <branch> \
  --title "<type>: <Subject>" \
  --body-file <body-file>
```

- Pass the body through a file because it contains newlines; do not squeeze it into a single `--body` line.
- Add `--draft` for work in progress.
- After creation, show the returned URL; `gh pr view --web` opens it.
- If the CLI is missing or unauthenticated, fall back to Method 1. Do not install or authenticate the CLI without the user's approval.

### Updating an Existing Pull Request

1. Refresh the target branch and review the complete change:
   ```bash
   git fetch origin <base>
   git diff origin/<base>...HEAD --stat
   git log --oneline origin/<base>..HEAD
   ```
   Review the whole `origin/<base>...HEAD` change, not only the latest commit, and compare it with the pull request title and description.
2. Rebase when HEAD does not contain the latest `origin/<base>` and the update needs the new base:
   ```bash
   git rebase origin/<base>
   ```
   Require a clean worktree, abort and report conflicts instead of resolving them silently, and do not rewrite published history merely because the branch is behind.
3. Default to a new commit followed by a normal push:
   ```bash
   git commit
   git push
   ```
4. Amend only when the user explicitly selects it, and confirm the required force push separately:
   ```bash
   git commit --amend
   git push --force-with-lease=<branch>:<expected-remote-sha>
   ```
   Pass the expected remote tip so an unexpected push aborts the update. Never force-push a branch other contributors use.
5. Update the pull request title and body when the scope, validation, or limitations change, then check the CI status and review verdicts for the current HEAD. Report pending and failed checks separately; passing automation does not mean the review is complete.

### Handling Review Feedback

- Review comments do not authorize code changes. Apply fixes within the authorization already granted for this task and ask before expanding the scope.
- Evaluate each comment against the code and the repository rules, then fix and validate the actionable ones.
- Resolve a thread only after the fix is pushed and verified. Suggestions that are not adopted need a human decision before the thread is resolved.
- Reply with evidence when disagreeing instead of ignoring the comment.

### Pre-submission Checklist

Before requesting review, confirm:

- Every contribution commit has a nonempty title, a blank second line, an issue reference, and an author-matching `Signed-off-by` trailer.
- No `Co-authored-by` or `Signed-off-by` trailer names an AI tool.
- The pull request description links at least one open issue outside HTML comments, using `Refs #123` or `Closes #123`.
- The description follows the body template and records only validation that actually ran, naming hardware-dependent cases that were skipped.
- The branch is based on the current target branch, and rewritten history was force-pushed only with the expected-SHA lease.

## Complete Interaction Workflow

> **Interaction principle**: Present the parameter checklist once so the user can provide values together. Use defaults or infer optional values from the diff. Ask follow-up questions only for missing required values, such as the issue reference or validation details. After collecting the values, obtain authorization for the commit and the push separately rather than treating supplied metadata as permission to perform those actions.

### Parameter Checklist

| Parameter | Description | Default |
|---|---|---|
| Type | `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, or `chore` | Infer from the diff |
| Issue | Open issue number for the `Refs`/`Closes` trailer | Required; open an issue first when none exists |
| Branch | Personal development branch | Current branch, unless it is the base branch |
| **Amend?** | Amend the latest commit or create a new one | No; create a new commit |
| Validation | Tests and configurations actually run | Ask; required for the pull request body |
| Base branch | Pull request target | `main`, unless the user selects another branch |
| Draft PR | Work-in-progress pull request | No |
| PR title | Pull request title | Commit subject |
| PR body | Problem, solution, limitations, validation | Assemble from the commit and validation input |

### Step 0: Select the Branch

1. **Inspect the current branch**:
   - Run `git branch --show-current`.
   - Run `git status` to inspect local changes.
   - `main` is the default base branch, not a universal one. Confirm the intended target when the change belongs to a release, maintenance, or other long-lived branch.

2. **Ask the user to select a branch**:
   - If already on a personal development branch other than the base branch, ask:
     > Currently on `<branch_name>`. Continue on this branch or create a new branch?
   - If on the base branch (normally `main`), ask:
     > Currently on `<base_branch>`. Please provide a personal development branch name.

3. **Create or select the branch**:
   - Suggest `<type>/<short-description>` with lowercase letters, digits, and hyphens, such as `fix/dispatch-layout`, but accept the user's chosen name.
   - With a clean working tree, start from the current base branch: run `git fetch origin <base>`, then `git checkout -b <branch-name> origin/<base>`.
   - With uncommitted changes, use `git checkout -b <branch-name>` from the current checkout so the changes are preserved.
   - If switching the base requires stashing, use a uniquely tagged stash with `-u`, capture its exact reference, restore it with `git stash apply`, and drop only that entry after verifying restoration. Do not use bare `git stash` or `git stash pop`.
   - Never commit directly on the base branch.

### Step 1: Generate the Commit Message

1. **Inspect repository state**:
   - Run `git status` to inspect changed files.
   - Inspect both staged and unstaged statistics with `git diff --cached --stat` and `git diff --stat`.
   - Read both `git diff --cached` and `git diff` to understand the intended commit scope.

2. **Generate or collect commit information**:
   - Generate the **title** and **body** from the diff.
   - Choose the **type** using the generation guidelines.
   - If the user selects **amend**, read the latest message with `git log -1 --pretty=format:%B` and extract the type, issue references, sign-off, and existing body, then present them as defaults for confirmation.
   - For a **new commit**, or when extraction fails, ask for the numeric **GitHub issue number** and the **validation** that was performed. Ask for the type only if it cannot be inferred.
   - Confirm `git config user.name` and `git config user.email` so the generated sign-off is valid.

3. **Present the commit message**:
   - Show the complete message, including the trailers that `git commit -s` will append.
   - Ask the user to confirm it and authorize creating the commit.

### Step 2: Create the Commit

4. **Stage the selected files**:
   - Run `git status` to inspect unstaged and untracked files.
   - Ask which files to include; stage explicitly selected paths and exclude secrets, credentials, generated build outputs, caches, and unrelated changes.
   - Run `git add <files>`.

5. **Create the commit**:
   - Default to a new commit with sign-off:
   ```bash
   git commit -s -m "$(cat <<'EOF'
   <commit message here>
   EOF
   )"
   ```
   - Use `git commit --amend` only when the user explicitly selects and authorizes it. Keep the existing sign-off instead of duplicating it.
   - Verify the result with `git log -1 --pretty=format:%B` and confirm the sign-off matches the author.

### Step 3: Push and Open the Pull Request

6. **Push the branch**:
   - Present the push command and obtain authorization before executing it:
   ```bash
   git push --set-upstream origin <branch>
   ```
   - For later updates on the same branch, a plain `git push` is enough.
   - When the remote already contains the branch and local history was rewritten, `git push --force-with-lease` is required; confirm that separately.

7. **Open the pull request**:
   - **Apply defaults**:
     - Base branch: `main`, unless the user selected another target such as a release branch.
     - Title: the commit subject, or a clearer descriptive title when the change spans several commits.
     - Body: assembled from the problem, solution, limitations, validation, and issue reference.
     - Draft: off, unless the user requests work in progress.
   - Use `gh pr create` with `--body-file` when the CLI is available; otherwise provide the compare URL or the "Create a pull request" link printed by git, and the body text for the user to paste.
   - Obtain authorization before creating the pull request.

8. **Confirm the result**:
   - Show the pull request URL.
   - Report the validation that is recorded and explicitly state which hardware-dependent cases were not run.
   - On failure, help diagnose the cause.

9. **Update an existing pull request**:
   - Default, without amend: create a new commit and push again; the pull request updates automatically.
   - With an explicitly selected amend: amend the commit, then separately confirm the required `git push --force-with-lease`.
   - Update the pull request body when the scope, validation, or limitations change.

## Example Workflow

```text
User: /commit

Assistant:
Checking the current branch...
Currently on main. Please provide a personal development branch name.

User: fix/dispatch-capacity

Assistant:
Creating the branch from the current target:
git fetch origin main
git checkout -b fix/dispatch-capacity origin/main

Analyzing changes...
Generated title: fix: validate dispatch buffer capacity

Please provide the GitHub issue number and the validation performed.

User: #123, tests/elastic/test_ep.py on 8x M890

Assistant:
Generated commit message:
---
fix: validate dispatch buffer capacity

- reject insufficient capacity before launching communication
- preserve the existing receive layout and handle contract

Refs #123
Signed-off-by: Your Name <your@email.com>
---
Confirm the message and create the commit with sign-off? (y/n)

User: y

Assistant: Commit created and sign-off verified.
Push the branch and open a pull request against main:
git push --set-upstream origin fix/dispatch-capacity
gh pr create --base main --head fix/dispatch-capacity \
  --title "fix: reject oversized dispatch buffers before launch" \
  --body-file /tmp/pr-body.md

Authorize the push and pull request creation? (y/n)

User: y

Assistant:
Branch pushed and pull request created.
PR link: <link returned by GitHub>
Recorded validation: tests/elastic/test_ep.py on 8x M890.
Not run: multi-host internode paths.
```

### Amend Example: Reuse the Latest Commit Message

```text
User: /commit

Assistant:
Checking the current branch...
Currently on fix/dispatch-capacity. Continue on this branch? (y/n)

User: y

Assistant:
Amend selected. Extracted defaults from the latest commit message:
- Type: fix
- Issue: #123
- Sign-off: Your Name <your@email.com>
- Validation (from the pull request body): tests/elastic/test_ep.py on 8x M890

Confirm or correct these values, such as "Confirm" or "Set issue to #456".

User: Confirm

Assistant:
Generated commit message:
---
fix: validate dispatch buffer capacity

- reject insufficient capacity before launching communication
- preserve the existing receive layout and handle contract
- cover the zero-token and expanded-layout paths

Refs #123
Signed-off-by: Your Name <your@email.com>
---
Confirm the message and amend the latest commit? (y/n)

User: y

Assistant: Commit amended; the existing sign-off was preserved.
The branch was rewritten, so the update requires a force push with the expected remote tip:
git push --force-with-lease=fix/dispatch-capacity:<expected-remote-sha>

Authorize this force push? (y/n)

User: y

Assistant:
Branch force-pushed; the existing pull request was updated automatically.
PR link: <link returned by GitHub>
```

## Important Notes

- Follow the user's language preference for conversation; keep commit messages, pull request text, and git commands in English.
- **Do not commit directly on the base branch (normally `main`)**; create a personal development branch first.
- **Do not use an internal task ID, `refs/for`, `refs/drafts`, or `-o issue=` push options**; this repository reviews changes through GitHub pull requests.
- Every commit needs an author-matching DCO sign-off; create commits with `git commit -s` and verify it with `git log -1 --pretty=format:%B`.
- Do not add AI tool attribution as `Co-authored-by` or `Signed-off-by`.
- Reference at least one real, open issue in every pull request. Do not invent issue numbers, identities, or test results.
- Default pull request updates to a new commit and normal push. Amend and force push require explicit authorization; use `--force-with-lease` and never rewrite a branch others depend on.
- Report only validation that was actually performed, and name the hardware-dependent cases that were skipped.
- Respect protected-branch settings: submit through pull requests instead of pushing directly or changing repository permissions.
- If a push fails, check:
  - Whether an open pull request already contains the same changes.
  - Push permissions and available write access to the repository.
  - Whether `origin/<base>` is reachable and the branch is based on the latest `<base>`.
  - Network connectivity and SSH/credential configuration.