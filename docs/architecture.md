# Architecture

The package has five modules. Two feed a fit: a topic-frequency estimate and a reference-existence score. No module asks a language model for references; the model's output and its size are supplied by the user.

![Two measurements feed one fit](assets/figures/pipeline-light.svg#only-light)
![Two measurements feed one fit](assets/figures/pipeline-dark.svg#only-dark)

```mermaid
graph LR
    DD["data_downloader.py<br/>CorpusDownloader"] -->|abstracts and wiki JSON files| IB["index_builder.py<br/>IndexBuilder"]
    IB -->|gzipped JSON index| CO["corpus.py<br/>CorpusFrequencyEstimator"]
    CO -->|log10 frequency| USER["your records"]
    OR["oracle.py<br/>ReferenceOracle"] -->|score 0 to 1| USER
    USER -->|param_count, doc_freq_raw, recall_score| SF["sigmoid_fitter.py<br/>SigmoidScalingLaw"]
```

The arrow into "your records" is manual: the package does not assemble records itself.

## Modules

### `data_downloader.py`

`CorpusDownloader(cache_dir=None)` caches under `~/.cache/confabulation_scaling/`.

- `fetch_arxiv_abstracts(n=50000) -> Path`: runs ten machine-learning search queries on Semantic Scholar and saves up to `n` title and abstract records to `arxiv_abstracts.json`.
- `fetch_wikipedia_sample(n=10000) -> Path`: saves up to `n` random Wikipedia article introductions (up to 1200 characters each) to `wikipedia_sample.json`.

Both return the cached file when it already holds at least `n` records. Both use public web APIs and are slow for large `n`. A known defect: `fetch_wikipedia_sample` retries a failed request without limit, so it does not return when the network is down.

### `index_builder.py`

`IndexBuilder` turns the two JSON files into an index.

- `build(abstracts_path, wiki_path) -> dict`: lowercases and splits each document into alphanumeric tokens, collects every one-word and two-word phrase, and stores documents per million for each phrase. A `_meta` key holds the document count.
- `save(index, path)` and `load(path)`: gzipped JSON.

### `corpus.py`

`CorpusFrequencyEstimator(index_path=None)` loads the index lazily. The default path is `src/confabulation_scaling/data/index.json.gz`, which is not in the repository.

- `estimate(topic) -> float`: returns `log10(f + 1)`, where `f` is the highest per-million value among the topic's words and word pairs.

### `oracle.py`

`ReferenceOracle(timeout=15)` checks whether a reference exists.

- `verify(reference) -> float`: sends the title to CrossRef and Semantic Scholar, takes up to five candidates from each, and returns the best score: 0.6 title similarity, 0.3 year match (1.0 for the same year, 0.8 for one year apart), 0.1 first-author surname similarity. It returns 0.0 for an empty title or when no candidate is found, including when a request fails.

### `sigmoid_fitter.py`

`SigmoidScalingLaw` fits `recall = sigmoid(alpha * log10(params) + beta * log10(frequency + 1) + gamma)`.

- `fit(records) -> dict`: least squares with SciPy `curve_fit`; `alpha` and `beta` are constrained to be non-negative.
- `predict(param_count, doc_freq_raw) -> float`.
- `predict_with_ci(param_count, doc_freq_raw, z_score=1.96) -> dict`: a prediction with `ci_lower` and `ci_upper`, from the fit covariance propagated through the sigmoid.

## Tests

`tests/` holds 21 test functions that use synthetic records and mocked network calls (`conftest.py` provides the fixtures). Run them with `pytest tests/`.
