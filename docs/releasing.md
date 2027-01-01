# Release procedure

The manual publishing workflow is in `.github/workflows/release.yml`. It accepts a reviewed version tag from the repository's default branch, builds and tests the tagged source, and publishes through the protected `pypi` environment.

## Connect and verify the repository

After approval to commit and push, stage the reviewed files and commit on `main`. The destination is the existing `Harsha754-ml/AccelSpec` repository. When `origin` is absent and the local branch is still `master`, run:

```console
git branch -m main
git remote add origin https://github.com/Harsha754-ml/AccelSpec.git
git push -u origin main
```

Wait for the Windows and Ubuntu jobs on Python 3.11 and 3.12 to pass. Enable private vulnerability reporting in the repository security settings. Keep the current build unpublished while preparing the release.

## Configure publication when authorized

1. In GitHub, create the `pypi` environment under **Settings → Environments**. Restrict deployment to `main` and add required reviewers if available.
2. Confirm the maintainer controls the normalized PyPI project name `accelspec` or can register it. Use [PyPI's publisher page](https://pypi.org/manage/account/publishing/) to add a pending publisher for a new project. For an existing project, add a publisher in that project's settings.
3. Configure GitHub owner `Harsha754-ml`, repository `AccelSpec`, workflow filename `release.yml`, and environment `pypi`. Use [PyPI's trusted publishing instructions](https://docs.pypi.org/trusted-publishers/) for the registration.
4. Review `.github/workflows/release.yml` on `main`. Confirm that the hosted CI matrix passes for the release commit.
5. Tag the reviewed commit. Push the tag after confirming that its version matches `pyproject.toml`.

```console
git switch main
git pull --ff-only origin main
git tag -a v0.3.0 -m "AccelSpec 0.3.0"
git push origin refs/tags/v0.3.0
```

6. Dispatch the publish workflow from `main` and supply the tag. The build verifies the tag is reachable from the default branch and matches the package version, then runs tests and checks both distributions. The publish job receives OIDC permission and waits for any configured environment approval.

```console
gh workflow run release.yml --repo Harsha754-ml/AccelSpec --ref main -f tag=v0.3.0
gh run list --repo Harsha754-ml/AccelSpec --workflow release.yml --limit 1
```

7. Verify the workflow result, package hashes and attestations on PyPI. Install the released version in a clean environment. Download the `python-distributions` artifact from the verified workflow run and compare both distribution hashes with PyPI. Attach the matching distributions when creating the GitHub release.

```console
uv run --isolated --no-project --with accelspec==0.3.0 accelspec --version
gh run download RUN_ID --repo Harsha754-ml/AccelSpec --name python-distributions --dir release-dist
gh release create v0.3.0 release-dist/accelspec-0.3.0-py3-none-any.whl release-dist/accelspec-0.3.0.tar.gz --repo Harsha754-ml/AccelSpec --verify-tag --title "AccelSpec 0.3.0" --notes-file docs/release-notes.md
```
