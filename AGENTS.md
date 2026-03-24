# Agent Instructions (EconomyAgent)

## Canonical Workspace Path

This project’s canonical working directory is:

- `D:\EconomyAgent\EconomyAgent`

Even if your current `cwd` is a Codex worktree on `C:\...`, **always run commands and apply patches against the D drive path** to avoid “file not found” issues after context compression.

## Command Conventions

- Prefer absolute paths, or use `git -C D:/EconomyAgent/EconomyAgent ...`
- For backend commands:
  - `cd D:\EconomyAgent\EconomyAgent\backend`
  - Use the repo’s venv: `.\venv\Scripts\python ...`

## Safety

- Do not commit secrets. `.env` and `backend/.env` are ignored by `.gitignore`.

