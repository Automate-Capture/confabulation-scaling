# Research

## The question

Language models sometimes cite papers that do not exist. The idea behind this repository is that the rate should depend on two quantities that can be measured: the number of parameters in the model, and how often the topic appears in text. The question is whether recall of real references follows a smooth curve in those two quantities, of the form

```
recall = sigmoid(alpha * log10(params) + beta * log10(frequency + 1) + gamma)
```

where `frequency` is documents per million in a reference corpus. The code supplies the curve fit, a topic-frequency estimate from a small corpus index, and a score for whether a reference exists. See [Architecture](architecture.md).

## What is and is not measured

Nothing here is measured on a real model. The repository holds no collected references, no recall scores, no corpus index and no results file. The only fit that has been run is on synthetic records generated from a known formula (see the [Quick Start](getting-started/quick-start.md)); it recovers the formula's coefficients and says nothing about real models.

Not tested:

- whether recall follows this curve for any language model;
- whether a small corpus index is a usable stand-in for training-data frequency (arXiv abstracts found through Semantic Scholar search and random Wikipedia introductions are a narrow sample);
- how well the oracle's title, year and author score separates real references from invented ones.

## The paper

The paper in `paper/` (`main.tex`, built to `Confabulation-Scaling-Young2026.pdf`) first reported hallucination rates for 7B, 13B and 70B models on 50 topics and an R-squared of 0.89. No data, prompts, model-calling code or results file in the repository supports those numbers, and the paper described the code differently from how it is written (an oracle that wraps an LLM API and a maximum-likelihood fit, against a reference checker and a least-squares fit). The paper now carries a dated correction that removes the numbers and describes the code as it is.

## Related work

The scaling-law framing follows Kaplan et al. (2020), *Scaling laws for neural language models* (arXiv:2001.08361), and Hoffmann et al. (2022), *Training compute-optimal large language models* (arXiv:2203.15556). Surveys of hallucination: Ji et al. (2023), *Survey of hallucination in natural language generation* (ACM Computing Surveys 55(12)); Huang et al. (2023), *A survey on hallucination in large language models* (arXiv:2311.05232); Zhang et al. (2023), *Siren's song in the AI ocean: a survey on hallucination in large language models* (arXiv:2309.01219).
