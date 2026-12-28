# Phase VIII | Language models and retrieval

Run from the repository root in a fresh Python 3.12 environment with SQLite extension loading enabled.

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-nlp.txt
export HF_HUB_OFFLINE=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m nlp.run --seed 42 --n 24
python -m unittest discover -s nlp/tests -v
Rscript nlp/check.R
python -m nlp.run --seed 17 --n 96 --out outputs/viii_large
```

### What to inspect

* [Fixtures](../data/synthetic/phase_viii/) contain 72 fictional policy statements and 84 questions for seed 42. Each product has three independent durations. The unsupported cases ask about unknown products or prices. The generator lowercases via Unicode case folding after NFKC normalization. The R check expects the default extractive run.
* **Classification** uses TF-IDF unigrams and bigrams with logistic regression. It holds out products and drops product IDs and explicit topic names from inputs. The remaining template words are easy clues.
* **Embeddings** train skip-gram Word2Vec and subword FastText with Gensim, plus a PyTorch GloVe weighted log-cooccurrence objective. vectors.npz stores aligned rows. The three PCA panels have independent axes. These descriptive embeddings see the full corpus.
* **Language models** use small randomly initialized Hugging Face BERT and GPT-2 models with learned positional embeddings. A training-only word vocabulary maps held-out product codes to UNK. BERT reconstructs a masked topic. A rank-four LoRA update then trains only the value projection adapter on the same task. GPT-2 predicts next tokens. The saved gpt directory contains a local checkpoint and vocabulary. The separate top-one MoE head routes frozen GPT states to three experts with a balancing loss.
* **Retrieval** indexes the full evidence corpus using TF-IDF and truncated SVD. SQLite with sqlite-vec scans normalized vectors by cosine distance. Valid requests require one recognizable product code and one supported intent. Hybrid retrieval adds documents matching that product ID, then prioritizes the requested topic. No gold question answers enter ranking. search.db is rebuilt on each run. Use a dedicated output directory.
* **Evaluation** writes results.csv and metrics.json. MRR@10 averages inverse gold-document rank on answerable questions, with zero for misses. recall10 measures vector candidate coverage. reranked_mrr10 includes identifier recovery. Exact match requires both duration and citation. Unsupported queries must yield UNKNOWN without a citation. The PNG shows projected vectors, training losses, ranking and expert utilization. The loss scales differ across objectives.

### Optional local generation

With an Ollama server running on loopback and an installed local model, replace MODEL_NAME below.

```sh
python -m nlp.run --ollama-model MODEL_NAME --out outputs/ollama
```

The default path extracts a duration directly. The optional path sends the chosen evidence and question to the local generate endpoint. It accepts only the exact duration, counts mismatches as rejected outputs and abstains on rejection. An unavailable server raises an error. CI mocks both matching and fabricated responses. This narrow check cannot detect arbitrary hallucinations. Template accuracy and toy perplexity should not be extrapolated to natural documents. The GPT sample is independent of the evidence pipeline.

### References

[GloVe](https://nlp.stanford.edu/pubs/glove.pdf) · [BERT](https://huggingface.co/docs/transformers/en/model_doc/bert) · [LoRA](https://arxiv.org/abs/2106.09685) · [Switch Transformers](https://arxiv.org/abs/2101.03961) · [Ollama generate](https://docs.ollama.com/api/generate)
