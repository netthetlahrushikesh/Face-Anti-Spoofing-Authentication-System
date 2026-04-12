# Release Checklist

## Pre-release

1. Pull latest `main` and ensure working tree is clean.
2. Verify CI is green.
3. Run local validation:
   - `python -m compileall app.py database.py inference.py src`
4. Verify model assets and LFS:
   - `git lfs ls-files`
5. Confirm no private data is tracked:
   - no local DB files,
   - no face enrollment images,
   - no embedding stores,
   - no tunnel/log artifacts.

## Versioning

1. Update changelog/release notes.
2. Create annotated tag:
   - `git tag -a vX.Y.Z -m "Release vX.Y.Z"`
3. Push branch and tag:
   - `git push origin main`
   - `git push origin vX.Y.Z`

## Post-release

1. Create GitHub release from the tag.
2. Attach release notes and known limitations.
3. Verify Docker workflow and README commands are still accurate.
