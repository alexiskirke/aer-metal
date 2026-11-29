# Releasing aer-metal to PyPI

You build and upload releases by hand, from an Apple Silicon Mac. The commands below
assume the repository root and an **arm64** Python 3.12 virtualenv at `.venv`
(`python -c "import platform; print(platform.machine())"` must print `arm64`).

## 1. Prepare

1. Set the version (currently `0.2.0a1`) in `pyproject.toml` (`[project] version`) and in
   `python/aer_metal/__init__.py` (`__version__`).
2. Add the release notes to `CHANGELOG.md`.
3. Run the full test suite on the Mac:

   ```bash
   .venv/bin/python -m pytest -q tests
   ```

## 2. Build

```bash
rm -rf dist
.venv/bin/python -m pip install --upgrade build twine   # or: uv pip install build twine
.venv/bin/python -m build                                # sdist + cp312-abi3 wheel (3.12, 3.13)
/opt/homebrew/bin/python3.11 -m build --wheel            # optional: cp311 wheel (any arm64 3.11)
.venv/bin/python -m twine check --strict dist/*
```

This produces the following, which cover CPython 3.11 to 3.13 on macOS arm64:

- `dist/aer_metal-X.Y.Z-cp312-abi3-macosx_13_0_arm64.whl`, the stable-ABI wheel for
  CPython 3.12 and later,
- `dist/aer_metal-X.Y.Z-cp311-cp311-macosx_13_0_arm64.whl`, if you ran the 3.11 step,
- `dist/aer_metal-X.Y.Z.tar.gz`, the sdist.

## 3. Test the built files in a fresh venv outside the repository

```bash
./tools/wheel_check.sh "$(.venv/bin/python -c 'import sys; print(sys._base_executable)')" \
    dist/aer_metal-*-cp312-abi3-macosx_13_0_arm64.whl py312_wheel
./tools/wheel_check.sh /opt/homebrew/bin/python3.11 dist/aer_metal-*.tar.gz py311_sdist
```

Each check writes a log to `logs/wheel_check_<label>.log` and its exit code to
`logs/wheel_check_<label>.done`, which must contain `0`.

## 4. Upload to TestPyPI first

```bash
.venv/bin/python -m twine upload --repository testpypi dist/*
# check that it installs (in a fresh arm64 venv):
python -m venv /tmp/am && /tmp/am/bin/pip install \
    --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ \
    aer-metal==X.Y.Z
cd /tmp && /tmp/am/bin/python -c "import aer_metal; print(aer_metal.__version__, aer_metal.device_info())"
```

## 5. Upload to PyPI

```bash
.venv/bin/python -m twine upload dist/*
```

Twine reads your credentials from `~/.pypirc` or from `TWINE_USERNAME=__token__` and
`TWINE_PASSWORD=<pypi API token>`. A version that has been uploaded cannot be replaced; to
fix a release, bump the version.

## 6. Tag and GitHub release

Tag the release commit and push the tag (`git tag vX.Y.Z && git push origin vX.Y.Z`).
Then attach the built files to a GitHub release (0.2.0a1 shown):

```bash
gh release create v0.2.0a1 --repo alexiskirke/aer-metal --title "aer-metal 0.2.0a1" \
    --notes-file <(awk '/^## 0.2.0a1/{f=1;next} /^## /{f=0} f' CHANGELOG.md) \
    dist/aer_metal-0.2.0a1-*.whl dist/aer_metal-0.2.0a1.tar.gz
```

0.2.0a1 is on PyPI (uploaded with twine and an API token, `TWINE_USERNAME=__token__`, from the clean public copy); the release files are a second source.

## CI

`.github/workflows/wheels.yml` is a draft workflow that you start by hand from the
Actions tab. It builds the same wheels on GitHub's `macos-14` arm64 runners. Hosted
runners are virtual machines and may not expose a usable Metal GPU, so their GPU tests are
allowed to fail. The local test in step 3 is the one that counts.
