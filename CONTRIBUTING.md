# Contributing to balance
We want to make contributing to this project as easy and transparent as
possible.

## Pull Requests
We actively welcome your pull requests.

1. Fork the repo and create your branch from `main`.
2. If you've added code that should be tested, add tests.
3. If you've changed APIs, update the documentation.
4. Ensure the test suite passes.
5. Make sure your code lints.
6. If you haven't already, complete the Contributor License Agreement ("CLA").

## Contributor License Agreement ("CLA")
In order to accept your pull request, we need you to submit a CLA. You only need
to do this once to work on any of Meta's open source projects.

Complete your CLA here: <https://code.facebook.com/cla>

## Issues
We use GitHub issues to track public bugs. Please ensure your description is
clear and has sufficient instructions to be able to reproduce the issue.

Meta has a [bounty program](https://www.facebook.com/whitehat/) for the safe
disclosure of security bugs. In those cases, please go through the process
outlined on that page and do not file a public issue.

## Code Requirements

### Coding Style
* 4 spaces for indentation rather than tabs
* 88 character line length

### Linting and Code Formatting

We use **ufmt** (µfmt) for code formatting and **flake8** for linting. This matches Meta's internal pyfmt tooling and ensures consistency between internal and external development.

**Installation:**
```bash
pip install -r requirements-fmt.txt
```

**Running formatters and linters:**
```bash
# Check formatting (doesn't modify files)
ufmt check .

# Auto-format code
ufmt format .

# Run flake8 linter
flake8 .
```

**Pre-commit hooks (optional but recommended):**
```bash
pip install pre-commit
pre-commit install
```

After installing pre-commit hooks, formatting and linting will run automatically on every commit.

**Configuration files:**
- `.flake8` - Custom flake8 configuration
- `pyproject.toml` - Configuration for ufmt, black, and usort
- `requirements-fmt.txt` - Pinned versions of formatting tools matching Meta's internal setup

### Static Type Checking
We use [Pyre](https://pyre-check.org/) for static type checking and require code to be fully type annotated.

### Unit testing
We strongly recommend adding unit testing when introducing new code. To run all unit tests, we recommend installing pytest using `pip install pytest` and running `pytest -ra` from the root of the balance repo.

### Documentation
* We require docstrings on all public functions and classes (those not prepended with `_`).
* We use the [Google docstring style](https://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_google.html) & use Sphinx to compile API reference documentation.
* Our [website](https://import-balance.org) leverages Docusaurus 2.0 + Sphinx + Jupyter notebook for generating our documentation content.
* To check for parsing errors, install the development dependencies and run `make html SPHINXOPTS=-W` from `sphinx/`.

## Website Development

### Overview
balance's website is also open source and part of this repository. balance leverages several open source frameworks for website development.
* [Docusaurus 2](https://docusaurus.io/): The main site is generated using Docusaurus, with the code living under the [website](https://github.com/facebookresearch/balance/tree/main/website) folder). This includes the website template (navbar, footer, sidebars), landing page, and main sections (Blog, Docs, Tutorials, API Reference).
  * Markdown is used for the content of several sections, particularly the "Docs" section. Files are under the [docs/](https://github.com/facebookresearch/balance/tree/main/website/docs/docs) folder
* [Jupyter notebook](https://fburl.com/55p6vvxo) is used to generate the notebook tutorials under the "Tutorials" section, based on our ipynb tutorials in our [tutorials](https://github.com/facebookresearch/balance/tree/main/tutorials) folder.
* [Sphinx](https://www.sphinx-doc.org/en/master/index.html) is used for Python documentation generation, populated under the "API Reference" section. Files are under the [sphinx](https://github.com/facebookresearch/balance/tree/main/sphinx) folder.


### Setup

To install the necessary dependencies for website development, run the following from the repo root:
```
python -m pip install -e '.[dev,did]'
```

### Adding Notebook Tutorials
All our notebook tutorials are housed under the [tutorials](https://github.com/facebookresearch/balance/tree/main/tutorials) folder at the root of the repo. We use these notebooks as the source of truth for the "Tutorials" section of the website, executing & generating HTML pages for each notebook.

To add a new tutorial:
1. Check in your notebook (.ipynb) to our [tutorials](https://github.com/facebookresearch/balance/tree/main/tutorials) folder. We strongly suggest clearing notebook output cells. For a cell that renders a chart as an image, add a description to the cell's `metadata.alt` field.
2. Add the notebook's filename without `.ipynb` to the tutorial list in the "Building tutorial HTML" section of [`scripts/make_docs.sh`](https://github.com/facebookresearch/balance/blob/main/scripts/make_docs.sh).
3. Introduce a new .mdx page under the [website/docs/tutorials](https://github.com/facebookresearch/balance/tree/main/website/docs/tutorials) folder for the new tutorial. Use HTMLLoader to load the generated HTML e.g. `<HTMLLoader docFile={useBaseUrl('html/tutorials/my_tutorial.html')}/>`. [quickstart.mdx](https://github.com/facebookresearch/balance/blob/main/website/docs/tutorials/quickstart.mdx) is a good reference for the setup

To test the setup, see the [`Building & Testing Website Changes`](#building--testing-website-changes) section below.

Note: The generated HTML should not be checked into the main repo.

### Building & Testing Website Changes
We've developed a helper script for running the full website build process:

```
./scripts/make_docs.sh

# To start up the local webserver
cd website
yarn serve
```
Once the local webserver is up, you'll get a link you can follow to visit the newly-built site. See [Docusaurus docs](https://docusaurus.io/docs/deployment#testing-build-locally) for more info.

The build uses the checked-in Yarn lockfile. When changing website dependencies,
run `yarn install` in `website/` to update the lockfile before building.

## Deployment
We rely on Github Actions to run our CI/CD. The workflow files can be found [here](https://fburl.com/5kwhksbu).

In summary
* On every pull request, we run our "Build & Test" workflow, which includes PyTest tests, Wheels package builds, flake8 linting, and website build.
* We also run the same "Build & Test" suite nightly.
* On every push, we deploy a new version of the website. The `make_docs.sh` script is run from the main branch and the build artifacts are published to the `gh-pages` branch, which is linked to our repo's Github Page's deployment.

### Releasing a new version
To create a new release, simply navigate to the ["Release" page](https://github.com/facebookresearch/balance/releases) of the repo, draft a new release, and publish. The Github Action workflow should be triggered on publish and you should see a new version of the package live on PyPi in ~10 mins. You can check the status of the job via the [GH Actions tab](https://github.com/facebookresearch/balance/actions).

Guidelines when drafting a new release:
* Follow semantic versioning conventions when chosing the next version.
* The release's tag should only be the version itself (e.g. "0.1.0"). Do not add any prefixes like "v" or "version". The build process relies on proper formatting of this tag.

The Github Actions job is configured at [release.yml](https://github.com/facebookresearch/balance/blob/main/.github/workflows/release.yml).

### Changelog conventions

Every user-visible change needs an entry in
[`CHANGELOG.md`](https://github.com/facebookresearch/balance/blob/main/CHANGELOG.md).
The changelog is published to
[import-balance.org](https://import-balance.org/docs/docs/CHANGELOG/), so it is a
user-facing document, not an internal work log.

**Version heading.** `# X.Y.Z (YYYY-MM-DD)` at column zero, newest first. Work in
progress goes under `# X.Y.Z (unreleased)` until release day. Optionally close the
section with a compare link — note that tags carry **no** `v` prefix:
`https://github.com/facebookresearch/balance/compare/0.22.0...0.23.0`.

**Section order.** Use this order, omitting any section that is empty:

| Section | Contents |
| --- | --- |
| `Highlights` | Only when the release introduces a new *concept*, not just new functions (e.g. 0.19.0's class hierarchy, 0.23.0's outcome models). A short orientation paragraph plus links to the tutorial and design doc. |
| `Breaking Changes` | Anything that can break working user code. Always first after Highlights. |
| `Deprecations` | Pre-announced breakage. Name the version that will remove it. |
| `Compatibility` | Python / pandas / scikit-learn / OS support-matrix changes, dependency range changes, license changes. |
| `New Features` | New public API and behaviour. |
| `Bug Fixes` | Incorrect behaviour that is now correct. Prefix security fixes with `**Security:**` and the CVE. |
| `Documentation` | Docstrings, docs pages, tutorials. |
| `Code Quality & Refactoring` | Internal changes with no public API impact. |
| `LLM/GenAI` | `CLAUDE.md`, `.github/copilot-instructions.md`, and other AI-assistant context files. |
| `CI & Packaging` | Workflows, matrices, pins, formatters, badges. |
| `Tests` | Test coverage added. |
| `Contributors` | `@handle` list, including outside contributors. |

Do **not** add a `Misc` section — it was retired after 0.17.0. If an entry does not
fit a section, it is usually a feature or bug fix that needs a clearer title.

**Breaking changes always get their own section.** Do not announce breakage with a
`**Breaking:**` prefix inside `New Features`, `Bug Fixes`, or
`Code Quality & Refactoring` — a reader scanning only `Breaking Changes` will miss
it. If the full detail belongs in another section, leave it there and add a
one-line pointer under `Breaking Changes`. Every entry ends with a
`**Migration:**` line stating what the user must change; if a deprecation cycle was
skipped, say why.

**Flag silent numerical changes.** balance is a statistics library, so the most
dangerous change is one where identical code on identical data returns different
numbers. Prefix those entries with `**Numerical change:**` wherever they live, and
say whether they are a no-op in the common case. For example:

```markdown
- **Numerical change: `rake()` now incorporates per-row design weights.**
  ... No-op when design weights are uniform (the common case).
```

**Level of detail** is set by blast radius, not by how much work the change took:

* **Breaking change** — 2-4 lines plus `**Migration:**`. Never compressed, even when trivial.
* **New public API** — one lead sentence naming the exact symbol and signature, then
  sub-bullets *only* for non-default behaviour, error conditions, and invariants
  (what survives `adjust()`, what raises, what the default is). Send usage to the
  tutorial and API reference rather than duplicating a walkthrough.
* **Bug fix** — what was wrong, what is right now, and whether output values move.
* **Refactor** — one line, no sub-bullets. If it renames a public dict key or
  changes a public signature, it is not a refactor; promote it to `Breaking Changes`.

**Formatting.** Use a bolded lead sentence per entry with nested sub-bullets for
detail. Link the PR or issue inline where one exists
(`([#194](https://github.com/facebookresearch/balance/pull/194))`). Because
`scripts/make_docs.sh` copies this file and `CHANGELOG.md` into the Docusaurus docs
directory, **all links must be absolute URLs** — relative markdown links resolve
against the docs directory and break the website build, which runs with
`onBrokenLinks: 'throw'`.

## License
By contributing to balance, you agree that your contributions will be licensed
under the LICENSE file in the root directory of this source tree.
