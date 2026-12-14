# Installation

The repository is `confabulation-scaling`; the Python package is `confabulation_scaling`. Python 3.10 or later. The package is not published on PyPI, so install it from source.

```bash
git clone https://github.com/Automate-Capture/confabulation-scaling.git
cd confabulation-scaling
pip install .
pip install scipy python-Levenshtein
```

`pyproject.toml` declares only NumPy and requests. `sigmoid_fitter.py` imports SciPy and `oracle.py` imports `Levenshtein` (from `python-Levenshtein`), so the second `pip` line is needed for those two modules.

For development, add the test tools and run the tests:

```bash
pip install -e ".[dev]" scipy python-Levenshtein
pytest tests/
```

The documentation extra (`pip install ".[docs]"`) installs MkDocs Material to build this site.
