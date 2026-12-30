# Publish this repository

You sign in on your own Mac. Never paste a password, token or key into a chat, a file or a command in this project.

## 1. Install the tools

```bash
brew install git gh uv
```

## 2. Sign in to GitHub

```bash
gh auth login
```

Choose GitHub.com, HTTPS, and "Login with a web browser". The credential goes into the macOS Keychain.

## 3. Put your name on the commits

The commits were made with a placeholder author. Your GitHub settings, under Emails, show a private `noreply` address you can use so your real one stays hidden.

```bash
git config user.name "Your Name"
git config user.email "ID+username@users.noreply.github.com"
git rebase --root --exec 'git commit --amend --no-edit --reset-author'
git log --format='%h %an <%ae> %s'
```

Do this before the first push, because it rewrites history.

## 4. Check, then publish

```bash
uv sync
uv run pytest
git status
gh repo create ARM-VisionLab --public --source=. --push
```

The last command makes the repository public straight away. To look it over first, use `--private`, then change the visibility in the repository settings.

## 5. Confirm the automated checks

```bash
gh run watch
```

The checks run on an Arm Linux runner and an Apple Silicon runner. They have not run until this shows a result.

## Working routine

```bash
git switch -c stage-2-operator-profiling
# work, then:
uv run ruff format . && uv run ruff check . && uv run mypy && uv run pytest
git add -p
git commit -m "Add operator-level profiling"
git push -u origin HEAD
gh pr create
```

- Make one commit per completed idea, and say what it does in the imperative.
- Commit before measuring. Records from uncommitted code are labelled `uncommitted-code`.
- Merge only when the checks pass, then tag each milestone: `git tag -a v0.1.0 -m "Stage 1"`.

## What must never be committed

`.gitignore` already blocks model weights, exported models, `.env` files and keys. If a secret is ever pushed, revoke it first. Deleting the file does not remove it from history.
