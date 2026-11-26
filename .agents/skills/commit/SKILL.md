---
name: commit
description: Generate standardized commit messages and initiate code reviews through git push. Use when the user requests a commit, commit-message drafting, code-review submission, or a push to refs/for or refs/drafts.
tags: [git, commit, review]
---

Help the user complete the code submission and review workflow:
1. Generate a commit message that follows the required format.
2. Create the commit.
3. Initiate a code review using git push.

## Commit Message Format

```text
<MODULE>: <Subject>

<Optional detailed description>
to/fix #<AONE_ID>: <Aone description>
<Optional additional information>
Test Case: <Test description>
```

### Format Requirements
- Start the subject with a module prefix, such as `LLC:`, `commDocs:`, or `DeepEP:`.
- Include Aone information using `to` or `fix`, an ID prefixed with `#`, and a description separated by a colon.
- Include `Test Case:` and its description.
- Use an Aone item in a valid state, not closed, completed, or released.

### Commit Message Generation Guidelines

When analyzing `git diff`, generate the subject and detailed description as follows:

1. **Subject**:
   - Keep it concise, within 50 characters, and describe the core change.
   - Start the summary with a verb: Add / Fix / Refactor / Remove / Update / Simplify.
   - For DeepEP, focus on communication, buffers, kernels, or configuration changes.

2. **Detailed description**:
   - Inspect the changed functions, classes, and methods to summarize the intent.
   - For performance work, explain the optimization.
   - For bug fixes, explain the root cause and correction.
   - For new features, explain their purpose and usage.

3. **Choose `to` or `fix`**:
   - New files, methods, classes, or features: `to`.
   - Logic errors, crashes, or memory defects: `fix`.
   - Refactoring or optimization without a functional change: `to`.

## Code Review Submission Methods

Support two review-submission methods. When updating an existing review, **default to a new commit followed by a normal push, without force**. Amend only when the user explicitly selects it; confirm any required force push separately.

### Method 1: Push a Personal Branch and Create an MR in the Web UI

1. Push the personal branch and establish upstream tracking:
   ```bash
   git push --set-upstream origin <personal-branch>
   ```
   Running `git push` on a branch without upstream tracking also prints the command needed to establish it.
2. After a successful push, find the branch under "Branches" > "My Branches" in the repository UI and select "Create Review".
3. Select the destination branch, corresponding to the target after Gerrit's `refs/for/`; default to `master`.
4. Find the active review under "Code Reviews", including its CI build and test results.

**Update an existing review**: verify that the current branch is the user's personal development branch, then follow the selected update mode:
```bash
# Default: create a new commit and push normally.
git commit
git push
# Only when explicitly requested: amend the latest commit.
git commit --amend
# Confirm separately before updating rewritten remote history.
git push --force-with-lease
```
> Prefer a new commit and normal push. Amending rewrites the local commit and may require a force push if the original commit was already published. Use `--amend` and `--force-with-lease` only with explicit authorization.

### Method 2: Create an MR Directly Through refs/for

```bash
git push origin HEAD:refs/{for|drafts}/{destination-branch}/{local-branch} \
  -o title="Title" \
  -o description="Description" \
  -o issue=AONE_ID
```

#### Parameters
- **refs/for**: Create a formal code review eligible for merging after approval.
- **refs/drafts**: Create a WIP review; prefix the title with `WIP`.
- **destination-branch**: Select the merge target; default to `master`.
- **local-branch**: Identify the MR.
  - Reusing the same local branch appends changes to the existing MR.
  - Using a different local branch creates a new MR.

## Complete Interaction Workflow

> **Interaction principle**: Present the parameter checklist once so the user can provide values together. Use defaults or infer optional values from the diff. Ask follow-up questions only for missing required values, such as Aone ID or Test Case. After collecting the values, obtain authorization for the commit and push rather than treating supplied metadata as permission to perform those actions.

### Parameter Checklist

| Parameter | Description | Default |
|---|---|---|
| **Aone ID** | Numeric task or bug ID; required | New commit: none; amend: extract from the latest commit message |
| Aone description | Short description; may accompany the ID, such as `83676774 fix xxx` | New commit: derive from the diff; amend: extract from the latest commit message |
| to / fix | Change classification | Infer automatically; preserve the latest commit's keyword when amending |
| Branch | Development branch | Current branch, unless it is `master` |
| **Amend?** | Amend the latest commit or create a new one | No; create a new commit |
| Test Case | Testing performed | New commit: required; amend: extract from the latest commit message |
| Review type | `for` for formal review or `drafts` for WIP | `for` |
| Destination branch | Merge target | `master` |

### Step 0: Select the Branch

1. **Inspect the current branch**:
   - Run `git branch --show-current`.
   - Run `git status` to inspect local changes.

2. **Ask the user to select a branch**:
   - If already on a development branch other than `master`, ask:
     > Currently on `<branch_name>`. Continue on this branch or create a new branch?
   - If on `master`, ask:
     > Currently on master. Please provide a development branch name.

3. **Create or select the branch**:
   - If the user chooses the current branch, continue without switching.
   - If the user requests a new branch:
     - Ask for its name, such as `xxx_dev` or `xxx_branch`; do not impose a naming format.
     - Use `git checkout -b <branch-name>` when branching from the current checkout; this preserves local changes.
     - If switching the base requires stashing, use a uniquely tagged stash with `-u`, capture its exact reference, restore it with `git stash apply`, and drop only that entry after verifying restoration. Do not use bare `git stash` or `git stash pop`.

### Step 1: Generate the Commit Message

1. **Inspect repository state and determine the module**:
   - Run `git status` to inspect changed files.
   - Run `git rev-parse --show-toplevel` to identify the project.
   - Use the project name as the module; default to `DeepEP` without asking for confirmation.

2. **Generate or collect commit information**:
   - **Analyze the changes**:
     - Inspect both staged and unstaged statistics with `git diff --cached --stat` and `git diff --stat`.
     - Read both `git diff --cached` and `git diff` to understand the intended commit scope.
     - Generate the **subject** and **detailed description** from the diff.
     - Choose `to` or `fix` using the generation guidelines.
   - **Collect required information**:
     - If the user selects **amend**, read the latest message with `git log -1 --pretty=format:%B` and extract:
       - The `to` or `fix` keyword.
       - The Aone ID and description.
       - The description after `Test Case:`.
       Present these values as defaults for confirmation or correction.
     - For a **new commit**, or when extraction fails:
       - Ask for the numeric **Aone ID**.
       - Ask for the **Aone description**; accept it together with the ID, such as `83676774 fix xxx`.
       - Ask whether to use **to** or **fix** only if it cannot be inferred.
       - Ask for the **Test Case description**.

3. **Present the commit message**:
   - Show the complete message.
   - Ask the user to confirm it and authorize creating the commit.

### Step 2: Create the Commit

4. **Stage the selected files**:
   - Run `git status` to inspect unstaged and untracked files.
   - Ask which files to include; stage explicitly selected paths and exclude secrets or unrelated changes.
   - Run `git add <files>`.

5. **Create the commit**:
   - Use the approved message.
   - Default to a new `git commit`. Use `git commit --amend` only when explicitly selected and authorized.
   - Pass multiline messages through a HEREDOC:
   ```bash
   git commit -m "$(cat <<'EOF'
   <commit message here>
   EOF
   )"
   ```

### Step 3: Push and Initiate the Code Review

6. **Create an MR through refs/for**:
   - Use the current branch name as `local-branch`.
   - **Apply defaults**:
     - Review type: `for`, unless the user explicitly requests `drafts`.
     - Destination branch: `master`, unless another target was selected.
     - Title: commit subject.
     - Description: complete commit message with newlines replaced by spaces.
     - Issue: the supplied Aone ID.
   - Present the push command and obtain authorization before executing it:
   ```bash
   git push origin HEAD:refs/{for|drafts}/{destination-branch}/{local-branch} \
     -o title="Title" \
     -o description="Description with newlines replaced by spaces" \
     -o issue=AONE_ID
   ```
   - **Important**: `-o description` does not support newlines; replace them with spaces.

7. **Confirm the result**:
   - Show the push output.
   - On success, return the MR link provided by the server.
   - On failure, help diagnose the cause.

8. **Update an existing MR**:
   - **Default, without amend**: create a new commit and push again to `HEAD:refs/for/<destination-branch>/<same-local-branch>` without force.
   - **With an explicitly selected amend**: amend the commit, then separately confirm any required force push. For refs/for, use the review server's supported update mechanism; use `git push -f` only when explicitly authorized. For a personal branch, prefer `git push --force-with-lease` when a force update is authorized.

## Example Workflow

```text
User: /commit

Assistant:
Checking the current branch...
Currently on xxx_dev. Continue on this branch? (y/n)

User: y

Assistant:
Analyzing changes...
Generated subject: Fix xxx

Please provide the Aone ID and description.

User: 83676774 fix xxx

Assistant: Please provide the Test Case description.

User: tests/legacy/test_intranode.py

Assistant:
Generated commit message:
---
DeepEP: Fix xxx

Fix ICN fabric usage decision logic...
fix #83676774: fix xxx
Test Case: tests/legacy/test_intranode.py
---
Confirm the message and create the commit? (y/n)

User: y

Assistant: Commit created.
Submit the code review using refs/for:
git push origin HEAD:refs/for/master/personal/user_name/master \
  -o title="DeepEP: Fix xxx" \
  -o description="..." \
  -o issue=83676774

Authorize this push? (y/n)

User: y

Assistant:
Code review created.
MR link: <link returned by the server>
```

### Amend Example: Reuse the Latest Commit Message

```text
User: /commit

Assistant:
Checking the current branch...
Currently on xxx_dev. Continue on this branch? (y/n)

User: y

Assistant:
Amend selected. Extracted defaults from the latest commit message:
- Aone ID: 81510345
- Aone description: add agent skill for commit workflow
- to/fix: to
- Test Case: N/A

Confirm or correct these values, such as "Confirm" or "Set Aone ID to 12345678".

User: Confirm

Assistant:
Generated commit message:
---
DeepEP: Update commit skill with branch-MR flow and amend option

- Add personal-branch submission as a parallel review workflow
- Make --amend optional; default to a new commit and normal push
- Add a single parameter checklist for the submission workflow

to #81510345: add agent skill for commit workflow
Test Case: N/A
---
Confirm the message and amend the latest commit? (y/n)

User: y

Assistant: Commit amended.
Update the code review through refs/for with a force push:
git push -f origin HEAD:refs/for/master/xxx_dev \
  -o title="DeepEP: Update commit skill with branch-MR flow and amend option" \
  -o description="..." \
  -o issue=81510345

Authorize this force push? (y/n)

User: y

Assistant:
Code review updated.
MR link: <link returned by the server>
```

## Important Notes

- Follow the user's language preference for conversation; keep commit messages and git commands in English.
- **Do not commit directly on master**; select a development branch first.
- Let the user choose branch names without imposing a format.
- Default MR updates to a new commit and normal push. Amend and force push require explicit authorization.
- **Collect the Aone ID**; do not skip it. Accept the ID and description together.
- Confirm user input and authorization at the relevant action boundaries.
- Allow the user to revise earlier inputs at any step.
- If a push fails, check:
  - Whether an MR already contains the same changes.
  - Push permissions.
  - Whether the destination branch exists.
  - Network connectivity.
- Respect protected-branch settings: submit through the authorized review mechanism instead of pushing directly or changing repository permissions.
