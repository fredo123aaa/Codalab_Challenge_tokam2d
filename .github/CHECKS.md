# Repository checks

- **Balanced quality** checks changed Python, notebook and JSON syntax. It also runs CPU tests when `requirements-checks.txt` and `tests/test_*.py` are present.
- **Balanced secrets** scans new commits for credentials with Gitleaks. Manual runs scan the current source tree.

Other workflows run project tests and style checks where configured. Syntax and secret checks do not replace those tests.

- **Public integration smoke tests** builds the Docker runtime and runs
  `python -m pytest -q tests` against synthetic HDF5/XML fixtures. These tests
  exercise ingestion and scoring without private data or credentials. They use a
  deterministic fixture submission, not the production detector.
- **Optional private dataset integration** runs only by manual dispatch on
  `main`, requires organizer access and `OSF_DATA_TOKEN`, and retains the full
  private-data ingestion/scoring check. It is not a required public check.

Synthetic scores are correctness checks, not challenge evaluation results.
