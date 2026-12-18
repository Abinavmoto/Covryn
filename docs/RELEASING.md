# Releasing Covryn

PRs, pushes and ordinary workflow runs only build and test. The optional
release job creates a **draft** on GitHub. Registry uploads are separate
maintainer actions. The workflow needs no registry credentials.

## Check a candidate

1. Start with a clean, reviewed commit. Check the version in `Cargo.toml`
   and the matching guard in `scripts/install_built_wheel.py`. Maturin and
   the native Python extension both read the Cargo version. Check the
   distribution names and owner accounts before the first registry upload.
2. Run [the tests](../CONTRIBUTING.md#development-setup) and the
   [local package checks](INSTALLATION.md#build-from-source). Review the
   registry descriptions and the files included in the crate.

```sh
cargo package --locked --list
cargo publish --dry-run --locked
python -m pip install twine
python -m twine check --strict dist/*
```

## Prepare a GitHub draft

For an approved release tag, run the workflow manually at that tag. The
example below assumes `v0.1.0` already exists on the remote and points to
the reviewed commit.

```sh
gh workflow run ci.yml --ref v0.1.0 -f draft_release=true
```

The tag version must match the artifacts. After all jobs pass, the draft
includes four platform wheels, the Python source archive and `SHA256SUMS`.
Check the tag, release notes, platform names and checksums before publishing
the draft. Confirm a signed-out user can download a wheel from
[Releases](https://github.com/Abinavmoto/Covryn/releases).

## Publish packages

Use an authenticated maintainer environment on the same clean tag.
Download the exact release files into an empty directory on Linux.

```sh
mkdir release-files
gh release download v0.1.0 --dir release-files
(cd release-files && sha256sum --check SHA256SUMS)
python -m twine check --strict release-files/*.whl release-files/*.tar.gz
```

Only run the following commands when the version is approved for public
distribution. Use the registries' own credential stores and keep tokens
out of shell history and repository files.

```sh
cargo publish --locked
python -m twine upload release-files/*.whl release-files/*.tar.gz
```

Verify the published release from a clean environment outside the repository
with `python -m pip install --only-binary=:all: covryn==0.1.0` and
`python -m covryn.count --demo`. In a new Rust project, run
`cargo add covryn@=0.1.0 --features tracking` and `cargo check`.
Update the README once the public installs work.
