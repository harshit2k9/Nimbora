# Nimbora proposed fix set

Files in this branch:
- README.md: concise portfolio-facing landing page with architecture, setup, reproducibility, methodology and limitations.
- .github/workflows/ci.yml: Python 3.12 GitHub Actions workflow to install the development extra and run pytest.
- requirements.txt: clarifies that version ranges are compatibility constraints, not an exact lockfile.

Validation status:
- The workflow has not been run against GitHub Actions yet.
- No lockfile was generated; dependency resolution still needs to be tested in the target environment.
- pyproject.toml is intentionally unchanged because it already declares Python >=3.12, setuptools packaging, a src/ package layout and a dev extra.
