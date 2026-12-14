# API Reference

| Class (module) | Method | What it does |
|---|---|---|
| `CorpusDownloader` (`data_downloader`) | `fetch_arxiv_abstracts(n=50000) -> Path` | Saves up to `n` abstracts, found by ten machine-learning search queries on Semantic Scholar |
| | `fetch_wikipedia_sample(n=10000) -> Path` | Saves up to `n` random Wikipedia article introductions |
| `IndexBuilder` (`index_builder`) | `build(abstracts_path, wiki_path) -> dict` | Documents per million for every one-word and two-word phrase |
| | `save(index, path)`, `load(path) -> dict` | Gzipped JSON |
| `CorpusFrequencyEstimator` (`corpus`) | `estimate(topic) -> float` | `log10(f + 1)` where `f` is the highest per-million value among the topic's words and word pairs; default index path `src/confabulation_scaling/data/index.json.gz` |
| `ReferenceOracle` (`oracle`) | `verify(reference: dict) -> float` | Best match score over up to five CrossRef and five Semantic Scholar candidates; 0.0 for an empty title or no candidates |
| `SigmoidScalingLaw` (`sigmoid_fitter`) | `fit(records) -> dict` | Least-squares fit with SciPy `curve_fit`; `alpha` and `beta` are constrained to be non-negative |
| | `predict(param_count, doc_freq_raw) -> float` | Predicted recall |
| | `predict_with_ci(param_count, doc_freq_raw, z_score=1.96) -> dict` | Prediction with `ci_lower` and `ci_upper` from the fit covariance |

The package `__init__` exports only `__version__`; import each class from its module.

## `CorpusDownloader`

```python
from confabulation_scaling.data_downloader import CorpusDownloader

downloader = CorpusDownloader()                 # cache_dir defaults to ~/.cache/confabulation_scaling/
abstracts_path = downloader.fetch_arxiv_abstracts(n=500)
wiki_path = downloader.fetch_wikipedia_sample(n=200)
```

Both methods use public web APIs. A cached file with at least `n` records is reused.

## `IndexBuilder`

```python
from pathlib import Path

from confabulation_scaling.index_builder import IndexBuilder

builder = IndexBuilder()
index = builder.build(abstracts_path=abstracts_path, wiki_path=wiki_path)
builder.save(index, Path("corpus_index.json.gz"))
index = builder.load(Path("corpus_index.json.gz"))
```

Abstract files hold records with `title` and `abstract` (or `text`); Wikipedia files hold records with `title` and `text`. The returned dict maps each phrase to documents per million, plus a `_meta` entry.

## `CorpusFrequencyEstimator`

```python
from pathlib import Path

from confabulation_scaling.corpus import CorpusFrequencyEstimator

estimator = CorpusFrequencyEstimator(index_path=Path("corpus_index.json.gz"))
print(estimator.estimate("quantum computing"))  # log10(documents per million + 1)
```

Without `index_path` it looks for `src/confabulation_scaling/data/index.json.gz`, which is not in the repository. A topic with no known word gives 0.0. `SigmoidScalingLaw` takes the raw per-million value, so pass `10 ** estimate - 1` when feeding an estimate on.

## `ReferenceOracle`

```python
from confabulation_scaling.oracle import ReferenceOracle

oracle = ReferenceOracle(timeout=15)
score = oracle.verify({"title": "Scaling Laws for Neural Language Models", "year": 2020, "authors": ["Jared Kaplan"]})
```

`reference` needs a `title`; `year` and `authors` are optional. The score is 0.6 title similarity plus 0.3 year match plus 0.1 first-author surname similarity, for the best candidate.

## `SigmoidScalingLaw`

```python
from confabulation_scaling.sigmoid_fitter import SigmoidScalingLaw

law = SigmoidScalingLaw()
coefficients = law.fit(records)   # {'alpha': ..., 'beta': ..., 'gamma': ...}
law.predict(param_count=30e9, doc_freq_raw=75.0)
law.predict_with_ci(param_count=1e12, doc_freq_raw=75.0)  # {'prediction', 'ci_lower', 'ci_upper'}
```

Each record is a dict with `param_count`, `doc_freq_raw` (documents per million) and `recall_score` (0 to 1). The model is `sigmoid(alpha * log10(param_count) + beta * log10(doc_freq_raw + 1) + gamma)`. Fit with at least three records.
