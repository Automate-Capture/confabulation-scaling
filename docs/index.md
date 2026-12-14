# Confabulation Scaling

Confabulation Scaling is a set of Python tools for fitting a curve that relates how well a language model recalls real references to the model's size and to how common the topic is.

!!! warning "Status"
    An experimental implementation, installed from source. The pieces are tested only on synthetic data and mocked responses (21 test functions in `tests/`). The repository contains no measurements of any real language model and no trained or fitted result.

![Two measurements feed one fit](assets/figures/pipeline-light.svg#only-light)
![Two measurements feed one fit](assets/figures/pipeline-dark.svg#only-dark)

For a topic, `CorpusFrequencyEstimator` looks up how often it appears in a small corpus. A reference written by the language model being tested is scored by `ReferenceOracle` against CrossRef and Semantic Scholar. Records of model size, topic frequency and score are fitted by `SigmoidScalingLaw`, which then predicts recall for sizes and frequencies not measured.

## What the package contains

- A frequency estimate for a topic from a small corpus index (`CorpusFrequencyEstimator`, built with `CorpusDownloader` and `IndexBuilder`).
- A check of whether a reference exists (`ReferenceOracle`).
- A fit of `recall = sigmoid(alpha * log10(params) + beta * log10(frequency + 1) + gamma)` (`SigmoidScalingLaw`).

It does not contain the step that asks a model for references: you provide the model's output and its size.

## Install

```bash
git clone https://github.com/Automate-Capture/confabulation-scaling.git
cd confabulation-scaling
pip install .
pip install scipy python-Levenshtein
```

The package is not published on PyPI. See [Installation](getting-started/installation.md) and the [Quick Start](getting-started/quick-start.md).

## Pages

- [Quick Start](getting-started/quick-start.md): a fit on synthetic records, building a corpus index, checking one reference.
- [Architecture](architecture.md): the five modules and how data moves between them.
- [API Reference](reference.md): classes and methods as written.
- [Research](research.md): background, and what is and is not measured.

## License

MIT. See [LICENSE](https://github.com/Automate-Capture/confabulation-scaling/blob/master/LICENSE).
