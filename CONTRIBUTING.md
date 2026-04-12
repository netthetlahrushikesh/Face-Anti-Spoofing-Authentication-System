# Contributing Guide

Thanks for contributing.

## Development Setup

1. Create and activate virtual environment.
2. Install dependencies from `requirements.txt`.
3. Run the app locally and verify registration/login paths.

## Branch and Commit Rules

- Create feature branches from `main`.
- Keep commits small and focused.
- Use clear commit messages, for example:
  - `feat: add liveness threshold tuning`
  - `fix: prevent empty face ROI crash`
  - `docs: update model evaluation notes`

## Pull Request Requirements

Before opening a PR:

1. Ensure no secrets, local DB files, or user face data are included.
2. Run local syntax validation:
   - `python -m compileall app.py database.py inference.py src`
3. Confirm large model binaries remain tracked with Git LFS.
4. Update docs if behavior or setup changed.

## Code Style

- Follow existing project style and naming conventions.
- Prefer explicit variable names over shorthand in core auth logic.
- Keep functions focused and testable.

## Data and Privacy Rules

- Do not commit enrollment images from real users.
- Do not commit generated embedding stores.
- Do not commit local runtime databases or tunnel URLs.

## Questions

Use GitHub Discussions or Issues for non-sensitive questions.
Use the security policy for vulnerability reports.
