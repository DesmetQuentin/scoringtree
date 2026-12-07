# Roadmap to v2.0.0

v2.0.0 is the first public release. From then on the project follows regular semver, and pushing a `v*` tag triggers the release (`.github/workflows/release.yml`: CI, PyPI Trusted Publishing, GitHub release).

Until then, **do not push any tag**: it would publish to PyPI.

The steps are ordered on purpose. Anything that can change the API or the behavior comes first, because tests, docs and the changelog all describe it.

## 1. Independent review

- [ ] Run a one-off reviewer with no project background, read-only, on the whole repository. It reports ranked findings (file and line, failure scenario, confidence) for:
  - correctness bugs;
  - the public API, ahead of the semver freeze.
- [ ] Verify each finding, then triage it: fix, defer, or reject.

## 2. Bug fixes

- [x] Fix the confirmed bugs, each with a regression test and a `fix:` commit.
- [x] Check the likely weak spots regardless of the review: edge cases in `score/score.py` and `score/config.py`, `WeightedNode` arithmetic, parsing in `tree/construct.py` and `tree/io.py`, Windows paths.

## 3. Public API

- [x] Settle what is public: `__all__`, the subpackage exports, and which names become private (`_`-prefixed).
- [x] Make naming and signatures consistent.
- [x] Complete the docstrings and type hints of the public surface.
- [x] Apply the remaining breaking changes now. After v2.0.0 they cost a major version.

## 4. Dependencies

- [x] Revisit `bigtree>=0.20.1,<0.21` (coupled to bigtree internals): widen the range, or stop depending on those internals.
- [x] Revisit `pandas<3` and the lower bounds (checked by the `lowest-direct` CI job).
- [ ] Decide the supported Python range, and whether to add 3.14 to the CI matrix and the classifiers.

## 5. Test suite

- [ ] Audit relevance: drop redundant tests, make sure each test asserts behavior rather than implementation.
- [ ] Cover the two remaining gaps: `score/expression.py:69` and the `139->89` branch in `score/config.py`.
- [ ] Enforce 100% line and branch coverage with `fail_under = 100`, excluding only lines that are justified in a comment.
- [ ] Make the suite complete reliably: deterministic hypothesis settings in CI, no dependence on the network or leftover temporary files.
- [ ] Green on the whole CI matrix (Linux 3.10-3.13, macOS, Windows, minimum versions).

## 6. Packaging and PyPI

- [ ] Check that `scoringtree` is available on PyPI and TestPyPI.
- [ ] Review the metadata: description, keywords, project URLs (add Documentation and Changelog), classifiers (`Development Status` to `5 - Production/Stable`).
- [ ] Review the sdist contents (`example/`, tests) and `py.typed`.
- [ ] Configure Trusted Publishing for the `pypi` and `testpypi` environments.

## 7. README

- [ ] Write `README.md`: purpose, install (including the `polars` extra), a quickstart based on `example/example.py`, configuration basics, badges (CI, coverage, PyPI, Python versions), links to the docs and the changelog.
- [ ] Set it as `readme` in `pyproject.toml` so it renders on PyPI.

## 8. Documentation

- [ ] Set up MkDocs Material with mkdocstrings (a `docs` dependency group, `mkdocs.yml`, a `make docs` target).
- [ ] Write the pages: getting started, concepts (trees, weights, metrics, scoring profiles), configuration reference (`ScoringConfig`, the allowed expression subset), errors (`ConvergenceError`).
- [ ] Generate the API reference from the docstrings.
- [ ] Add a CI workflow: build with `--strict` on pull requests, deploy to GitHub Pages from `master`.

## 9. Changelog

- [ ] Write `CHANGELOG.md` in the Keep a Changelog format, rebuilt from the commit history. There are no tags, so find the past versions from the `build: set the version` commits.
- [ ] Group entries by Added, Changed, Fixed and Removed, and call out the breaking changes.
- [ ] Add an `Unreleased` section that becomes `2.0.0`.

## 10. Release dry run

- [ ] Set the version to `2.0.0rc1` and run the complete release workflow against TestPyPI.
- [ ] Install the result in a clean environment and smoke-test it.
- [ ] Fix whatever the dry run reveals in the workflow.

## 11. Release

- [ ] Set the version to `2.0.0` and date the changelog entry.
- [ ] Switch to regular semver: breaking changes bump the major from now on.
- [ ] Push the `v2.0.0` tag.
- [ ] Check the PyPI page, the GitHub release and the docs site.
- [ ] Remove this file.
