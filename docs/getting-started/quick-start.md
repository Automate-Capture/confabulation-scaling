# Quick Start

Install the package first (see [Installation](installation.md)). The examples use the real class names: `SigmoidScalingLaw`, `ReferenceOracle`, `CorpusDownloader`, `IndexBuilder` and `CorpusFrequencyEstimator`.

## Fit the curve

The records below are **synthetic**: they were generated from a known formula (alpha 2.0, beta 1.5, gamma -22), so the fit recovers those numbers and says nothing about real models. Each record needs `param_count`, `doc_freq_raw` (documents per million) and `recall_score` (0 to 1). At least three records are needed because there are three coefficients.

```python
import math

from confabulation_scaling.sigmoid_fitter import SigmoidScalingLaw

records = []
for params in [1e9, 7e9, 70e9, 175e9]:
    for freq in [1, 10, 100, 1000]:
        z = 2.0 * math.log10(params) + 1.5 * math.log10(freq + 1) - 22.0
        records.append({"param_count": params, "doc_freq_raw": freq, "recall_score": 1 / (1 + math.exp(-z))})

law = SigmoidScalingLaw()
print(law.fit(records))                                   # {'alpha': 2.0..., 'beta': 1.5..., 'gamma': -22.0...}
print(law.predict(param_count=30e9, doc_freq_raw=75.0))   # about 0.86
print(law.predict_with_ci(param_count=1e12, doc_freq_raw=75.0))  # {'prediction': ..., 'ci_lower': ..., 'ci_upper': ...}
```

`alpha` and `beta` are constrained to be non-negative in the fit.

## Estimate how common a topic is

There is no index in the repository (`src/confabulation_scaling/data/` is empty), so build one first. Downloading calls the Semantic Scholar and Wikipedia web APIs and is slow for large `n`:

```python
from pathlib import Path

from confabulation_scaling.corpus import CorpusFrequencyEstimator
from confabulation_scaling.data_downloader import CorpusDownloader
from confabulation_scaling.index_builder import IndexBuilder

downloader = CorpusDownloader()                      # caches under ~/.cache/confabulation_scaling/
abstracts = downloader.fetch_arxiv_abstracts(n=500)  # paper abstracts found through Semantic Scholar search
wiki = downloader.fetch_wikipedia_sample(n=200)      # introductions of random Wikipedia articles

builder = IndexBuilder()
index = builder.build(abstracts_path=abstracts, wiki_path=wiki)
builder.save(index, Path("corpus_index.json.gz"))

estimator = CorpusFrequencyEstimator(index_path=Path("corpus_index.json.gz"))
print(estimator.estimate("quantum computing"))       # log10(documents per million + 1)
```

`estimate()` returns the value already on a log scale, while `SigmoidScalingLaw` takes the raw per-million value and applies the log itself. To pass an estimate on, use `10 ** estimate - 1`.

## Check one reference

This queries CrossRef and Semantic Scholar over the network:

```python
from confabulation_scaling.oracle import ReferenceOracle

oracle = ReferenceOracle()
score = oracle.verify({"title": "Scaling Laws for Neural Language Models", "year": 2020, "authors": ["Jared Kaplan"]})
print(score)  # 0 to 1: 0.6 title similarity + 0.3 year match + 0.1 first-author surname similarity, best candidate
```

## Record fields

| Field | Meaning |
|---|---|
| `param_count` | Model parameter count (must be positive) |
| `doc_freq_raw` | Topic frequency in documents per million |
| `recall_score` | Score from 0 to 1, for example the output of `ReferenceOracle.verify` |
