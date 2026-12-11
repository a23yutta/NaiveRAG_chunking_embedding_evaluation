# Evaluating the Impact of Chunking Strategies and Embedding Models on Retrieval Performance in Naive RAG

Bachelor's thesis in Computer Science - Specialization in Systems Development, University of Skövde, Spring 2026.

This project studies how chunking strategies and embedding models affect retrieval performance in a Naive RAG (Retrieval-Augmented Generation) pipeline, using the GDPR as a legal corpus. It evaluates both the individual impact of these components and their interaction effects.


**Read more:** [Full thesis on DiVA](https://urn.kb.se/resolve?urn=urn%3Anbn%3Ase%3Ahis%3Adiva-26855)


## Research Questions

- **RQ1:** Which factor contributes more to retrieval performance in a Naive RAG pipeline applied to GDPR text: chunking strategy or embedding model?

- **RQ2:** To what extent is there an interaction effect between embedding models and chunking
strategies on retrieval performance in a Naive RAG pipeline applied to GDPR text?

## Experiment Design
A controlled factorial experiment with two factors:

| Factor | Levels |
|---|---|
| Chunking strategy | Recursive, token-based, sentence-based |
| Embedding model | OpenAI `text-embedding-3-small`, `text-embedding-3-large` |

Retrieval was scored with Recall@k, MRR and nDCG@k (via `rank-eval`). Results were analyzed with a two-way repeated measures ANOVA for main and interaction effects, followed by Tukey HSD post-hoc comparisons to identify which pairs differ significantly.

## Naive RAG Pipeline
The pipeline is a modular system with four main components: chunking, embedding, indexing and retrieval.

<img src="data/figures/Detailed_Naive_RAG_pipeline_overview.png" alt="RAG Pipeline Overview" width="600">

## Key Findings
- Both chunking strategy and embedding model had statistically significant effects, and chunking was the dominant factor.
- There was also a significant interaction effect.
- All effect sizes were small, so the differences have limited practical significance.
- Sentence-based chunking had the best overall performance, token-based chunking had the highest MRR.
- This points to a trade-off between ranking completeness and early precision: sentence-based chunking is more effective for robust retrieval quality, and token-based chunking suits cases where top-ranked accuracy matters most.
 
## Repository Structure

| Folder | What it does |
|---|---|
| `preprocessing/` | Extracts the GDPR text from the PDF and generates the evaluation queries (rule-based, then rewritten into natural language) |
| `naive_rag_pipeline/` | The RAG pipeline: chunking, embedding, indexing, retrieval and evaluation, plus the CLI entry point `run_experiments.py` |
| `analysis/` | Aggregates the repeated runs and runs the statistical analysis (ANOVA, Tukey HSD) |
| `data/` | Source PDF, extracted corpus, chunks, queries, results and figures |

## Data
The corpus is the GDPR (EU 2016/679) text from [GDPR](https://gdpr-info.eu/). More details are in the thesis.

The evaluation set contains 159 single-hop, fact-based QA pairs generated from the GDPR corpus.

## Running the Project
```bash
pip install -r requirements.txt
```
**No OpenAI API key is needed to reproduce the experiments.** The key was only used once to generate the natural-language queries and are not regenerated.

### CLI USAGE

CLI usage (commands) examples:

```bash
# Single run (default)
python naive_rag_pipeline/run_experiments.py --chunking sentence --embedding openai-small
 
# 5 repeated runs
python naive_rag_pipeline/run_experiments.py --chunking sentence --embedding openai-small --runs 5
 
# Full grid: 3 chunking x 2 embedding x 5 runs = 30 experiments
python naive_rag_pipeline/run_experiments.py --all --runs 5
```
