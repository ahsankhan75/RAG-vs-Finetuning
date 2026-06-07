# RAG vs Fine-Tuning: Formula 1 Knowledge Chatbot

A hands-on comparison of two dominant approaches for adapting large language models (LLMs) to domain-specific knowledge: **Retrieval-Augmented Generation (RAG)** and **Supervised Fine-Tuning (SFT)**. Both pipelines are built around the same domain—Formula 1 racing statistics from 1950 to 2024—and the same base model—**Meta Llama 3.2 1B Instruct**—so differences in behavior come from the adaptation method, not from the underlying model or data source.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Theoretical Background](#theoretical-background)
3. [How This Project Applies the Theory](#how-this-project-applies-the-theory)
4. [End-to-End Pipeline](#end-to-end-pipeline)
5. [Project Structure & Navigation Guide](#project-structure--navigation-guide)
6. [Dataset](#dataset)
7. [Setup & Installation](#setup--installation)
8. [Running the Project](#running-the-project)
9. [Architecture Deep Dive](#architecture-deep-dive)
10. [RAG vs Fine-Tuning Comparison](#rag-vs-fine-tuning-comparison)
11. [Design Decisions & Trade-offs](#design-decisions--trade-offs)
12. [GitHub Deployment Notes](#github-deployment-notes)
13. [References & Further Reading](#references--further-reading)

---

## Project Overview

Large language models are trained on broad internet-scale corpora. They excel at general reasoning and language, but they **do not reliably know niche, structured, or frequently updated facts**—such as Carlos Sainz's Q1/Q2/Q3 times at the 2019 United States Grand Prix. Two standard solutions exist:

| Approach | Core Idea | When Knowledge Lives |
|----------|-----------|----------------------|
| **RAG** | Retrieve relevant documents at query time, inject them into the prompt | External vector database |
| **Fine-Tuning** | Update model weights on domain-specific Q&A pairs | Inside the model parameters |

This repository implements **both** approaches on identical F1 data and provides scripts to:

1. **Scrape and compile** 32,000+ instruction–output pairs from the [Ergast F1 API](https://ergast.com/mrd/)
2. **Build a FAISS vector store** for semantic retrieval
3. **Run a RAG chatbot** (base Llama + retrieved context)
4. **Fine-tune Llama 3.2 1B** with TRL's `SFTTrainer`
5. **Benchmark a vanilla baseline** (no retrieval, no fine-tuning)

The goal is not just to build two chatbots, but to **study how each technique changes factual recall, hallucination risk, updateability, and operational cost**.

---

## Theoretical Background

### The Knowledge Gap in Pre-Trained LLMs

Pre-trained LLMs learn statistical patterns over text. They can *appear* to know facts because those facts appeared often in training data. But they:

- **Hallucinate** when facts are rare, ambiguous, or absent from pre-training
- **Cannot cite sources** unless explicitly given context
- **Go stale** as real-world data changes (new race results, new champions)
- **Confuse similar entities** (drivers, teams, years) under pressure

Domain adaptation closes this gap. RAG and fine-tuning are the two most widely deployed strategies.

---

### Retrieval-Augmented Generation (RAG)

**Definition:** At inference time, the system retrieves documents semantically similar to the user's query, concatenates them with the query into a prompt, and asks the LLM to generate an answer grounded in that context.

```
User Query
    │
    ▼
┌─────────────┐     ┌──────────────────┐
│  Embedding  │────▶│  Vector Store    │
│   Model     │     │  (FAISS)         │
└─────────────┘     └────────┬─────────┘
                             │ top-k docs
                             ▼
                    ┌──────────────────┐
                    │  Prompt Template │
                    │  {context}       │
                    │  Q: {question}   │
                    └────────┬─────────┘
                             ▼
                    ┌──────────────────┐
                    │  LLM Generation  │
                    └──────────────────┘
```

**Strengths:**
- Knowledge is **external and editable**—update the index without retraining
- **Traceable**—you can inspect which chunks were retrieved
- Works well when the base model already has strong language/reasoning skills

**Weaknesses:**
- Retrieval quality is a bottleneck (bad chunks → bad answers)
- Prompt length grows with context; latency increases
- The model may still ignore or misread retrieved text

**Key components in this project:**
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim, fast, good for semantic search)
- **Vector store:** FAISS (Facebook AI Similarity Search)
- **Orchestration:** LangChain `RetrievalQA` chain

---

### Supervised Fine-Tuning (SFT)

**Definition:** Continue training the LLM on a curated dataset of `(instruction, output)` pairs so that domain facts and response format are **encoded into the model's weights**.

```
Instruction Dataset (32K+ Q&A pairs)
    │
    ▼
┌──────────────────┐
│  Base LLM        │
│  Llama 3.2 1B    │
└────────┬─────────┘
         │ gradient updates
         ▼
┌──────────────────┐
│  Fine-Tuned LLM  │
│  (f1-llama3-local)│
└──────────────────┘
```

**Strengths:**
- **Fast inference**—no retrieval step at query time
- Can learn **style, format, and implicit patterns** across the domain
- Compact deployment—just ship the model weights

**Weaknesses:**
- **Expensive to update**—new facts require retraining or another adaptation pass
- Risk of **catastrophic forgetting** if not carefully regularized
- Harder to audit—knowledge is diffuse across billions of parameters
- Needs GPU resources and labeled data

**Key components in this project:**
- **Framework:** Hugging Face `transformers` + TRL `SFTTrainer`
- **Format:** Alpaca-style `instruction` / `output` pairs mapped to `prompt` / `completion`
- **Training:** 1 epoch, learning rate `2e-4`, gradient accumulation

---

### When to Use Which?

| Criterion | Prefer RAG | Prefer Fine-Tuning |
|-----------|------------|-------------------|
| Data changes frequently | ✅ | ❌ |
| Need source citations | ✅ | ❌ |
| Low-latency, offline inference | ❌ | ✅ |
| Limited GPU for training | ✅ | ❌ |
| Need consistent answer format/style | Partial | ✅ |
| Large proprietary document corpus | ✅ | Partial |

This project uses **both on the same F1 corpus** so you can empirically compare behavior on identical questions.

---

## How This Project Applies the Theory

### Shared Foundation: One Dataset, Two Adaptation Paths

Both pipelines consume the **same JSON dataset** (`f1_llama_dataset_all_data.json`), generated by `chatbot_finetune_dataset_generator.py` from the Ergast API. Each record follows:

```json
{
  "instruction": "What were the qualifying times for Carlos Sainz at the 2019 United States Grand Prix?",
  "input": "",
  "output": "Carlos Sainz qualified with times: Q1 = 1:33.042, Q2 = 1:32.427, Q3 = 1:32.031."
}
```

This ensures a **fair comparison**: any factual difference between RAG and fine-tuning reflects the adaptation method, not different source material.

---

### RAG Application (`chatbot_rag.py` + `vector_store_builder.py`)

**Step 1 — Index construction (`vector_store_builder.py`):**

Each dataset entry is flattened into a retrievable document:

```
Q: {instruction}
A: {output}
```

Documents are embedded with `all-MiniLM-L6-v2` and stored in a local FAISS index (`faiss_index/`).

**Step 2 — Retrieval at query time (`chatbot_rag.py`):**

- The user's question is embedded and matched against FAISS (`k=1`, similarity search)
- The top document is injected into a minimal prompt template:

```
{context}

Q: {question}
A:
```

- Llama 3.2 1B Instruct generates a continuation
- Custom post-processing parses the `Q:` / `A:` blocks to extract the clean answer

**Theory in practice:** The LLM never "memorized" Sainz's qualifying times. At query time, the vector store **injects** the correct fact into context, and the model's job is primarily **reading comprehension and formatting**—a much easier task than recall from parametric memory.

---

### Fine-Tuning Application (`chatbot_finetuning.py` + `chatbot.py`)

**Step 1 — Training (`chatbot_finetuning.py`):**

- Loads `f1_llama_dataset_all_data.json` via Hugging Face `datasets`
- Maps each row to `{prompt: instruction, completion: output}` for SFT
- Trains Llama 3.2 1B for 1 epoch with `SFTTrainer`
- Saves weights to `f1-llama3-local/`

**Step 2 — Inference (`chatbot.py`):**

- Loads the fine-tuned checkpoint from `./f1-llama3-local`
- Runs text generation directly—**no retrieval, no external index**

**Theory in practice:** The model's weights are nudged so that when it sees a question like *"Who won the 1950 British Grand Prix?"*, the most likely continuation aligns with *"Nino Farina driving for Alfa Romeo..."*. Knowledge is **internalized** rather than looked up.

---

### Baseline Application (`norag_model.py`)

Runs the **unmodified** Llama 3.2 1B Instruct on F1 questions with no retrieval and no fine-tuning. This establishes the **lower bound**—demonstrating how the base model hallucinates or refuses when domain facts are not in its pre-training distribution.

---

## End-to-End Pipeline

Follow this order if you are reproducing the project from scratch:

```
┌─────────────────────────────────────────────────────────────────┐
│  1. chatbot_finetune_dataset_generator.py                       │
│     Ergast API  →  f1_llama_dataset_all_data.json (32,314 pairs)│
└────────────────────────────┬────────────────────────────────────┘
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
┌─────────────────────────┐   ┌─────────────────────────┐
│  2a. vector_store_      │   │  2b. chatbot_finetuning │
│      builder.py         │   │      .py                │
│  JSON → FAISS index     │   │  JSON → SFT training    │
└────────────┬────────────┘   └────────────┬────────────┘
             ▼                             ▼
┌─────────────────────────┐   ┌─────────────────────────┐
│  3a. chatbot_rag.py     │   │  3b. chatbot.py         │
│  Base LLM + RAG         │   │  Fine-tuned LLM         │
└─────────────────────────┘   └─────────────────────────┘
              │                             │
              └──────────────┬──────────────┘
                             ▼
              ┌─────────────────────────┐
              │  4. norag_model.py      │
              │  Base LLM (no adaptation)│
              └─────────────────────────┘
```

---

## Project Structure & Navigation Guide

Use this section as a **map** when browsing the repository. Files are listed in the recommended reading order for a new visitor.

```
RAG vs Finetuning/
│
├── README.md                              ← You are here
├── requirements.txt                       ← Python dependencies
├── .gitignore                             ← Excludes large model weights from Git
│
├── chatbot_finetune_dataset_generator.py  ← START HERE: data pipeline
├── f1_llama_dataset_all_data.json         ← Generated dataset (32,314 entries)
│
├── vector_store_builder.py                ← RAG: build FAISS index
├── faiss_index/                           ← RAG: persisted vector store
│   ├── index.faiss                        ←   FAISS binary index (~47 MB)
│   └── index.pkl                          ←   Document metadata (~8 MB)
│
├── chatbot_rag.py                         ← RAG: inference chatbot
├── chatbot_finetuning.py                  ← Fine-tuning: training script
├── f1-llama3-local/                       ← Fine-tuning: saved model checkpoint
│   ├── config.json                        ←   Model architecture config
│   ├── generation_config.json             ←   Generation defaults
│   ├── model.safetensors                ←   Fine-tuned weights (~4.6 GB)
│   ├── tokenizer.json                     ←   Tokenizer vocabulary
│   ├── tokenizer_config.json
│   └── special_tokens_map.json
│
├── chatbot.py                             ← Fine-tuning: inference script
├── norag_model.py                         ← Baseline: vanilla LLM (no RAG, no FT)
│
└── Screenshot *.png                       ← Result screenshots from experiments
```

---

### File-by-File Reference

#### `chatbot_finetune_dataset_generator.py` — Data Layer

| What it does | Scrapes the [Jolpica Ergast F1 API](https://api.jolpi.ca/ergast/f1) for seasons 1950–2024 |
|--------------|---------------------------------------------------------------------------------------------|
| Key functions | `fetch_json()`, `get_total_rounds()`, `compile_f1_data()` |
| Output | `f1_llama_dataset_all_data.json` |
| Question types generated | Race finishing positions, race winners, fastest laps, qualifying times/positions, championship winners, career/yearly win & podium aggregates for drivers and constructors |

**Start here** if you want to understand where the knowledge comes from. The script handles rate limiting (`429` responses) with retries and builds cumulative statistics (wins, podiums, championships) in memory before flushing aggregate Q&A pairs.

---

#### `f1_llama_dataset_all_data.json` — Shared Knowledge Base

| Property | Value |
|----------|-------|
| Format | JSON array of `{instruction, input, output}` objects |
| Size | 32,314 entries (~6.6 MB) |
| Coverage | F1 seasons 1950–2024 |
| Used by | Fine-tuning script, vector store builder |

Each entry is a self-contained factual Q&A pair. The `input` field is always empty (pure instruction-following format).

---

#### `vector_store_builder.py` — RAG Index Builder

| What it does | Converts JSON Q&A pairs into LangChain `Document` objects and builds a FAISS index |
|--------------|-----------------------------------------------------------------------------------|
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Output directory | `faiss_index/` |
| Runtime | Minutes on CPU (depends on dataset size) |

Each document's `page_content` is formatted as `Q: ...\nA: ...` so retrieval returns complete question–answer pairs.

---

#### `faiss_index/` — RAG Vector Store

| File | Purpose |
|------|---------|
| `index.faiss` | Binary FAISS index of 384-dimensional embeddings |
| `index.pkl` | Serialized LangChain docstore mapping index positions to document text |

Loaded at runtime by `chatbot_rag.py` via `FAISS.load_local()`.

---

#### `chatbot_rag.py` — RAG Inference

| Class | `RAG_ChatBot` |
|-------|---------------|
| Base model | `meta-llama/Llama-3.2-1B-Instruct` (unchanged weights) |
| Retrieval | FAISS similarity search, `k=1` |
| Framework | LangChain `RetrievalQA` + `HuggingFacePipeline` |
| Notable logic | Custom answer extraction in `run()` — parses generated text for matching `Q:`/`A:` blocks |

**Key methods:**

| Method | Role |
|--------|------|
| `load_vectorstore()` | Loads FAISS index with HuggingFace embeddings |
| `load_custom_llm()` | Wraps Llama in a HuggingFace text-generation pipeline |
| `build_rag_chain()` | Wires retriever + LLM + prompt template into a QA chain |
| `build_rag_agent()` | Orchestrates all three loaders |
| `run(query)` | Invokes the chain and prints the parsed answer |

---

#### `chatbot_finetuning.py` — Fine-Tuning Training

| What it does | Supervised fine-tuning of Llama 3.2 1B on the F1 dataset |
|--------------|----------------------------------------------------------|
| Trainer | TRL `SFTTrainer` |
| Hyperparameters | 1 epoch, LR `2e-4`, batch size 1, grad accumulation 4 |
| Output | `f1-llama3-local/` (configurable; originally `/kaggle/working/f1-llama3-local`) |

**Note:** Paths in this file reference Kaggle notebook directories (`/kaggle/input/...`, `/kaggle/working/...`). Update them to local paths before running outside Kaggle (see [Running the Project](#running-the-project)).

---

#### `f1-llama3-local/` — Fine-Tuned Model Checkpoint

Contains the full Hugging Face model directory after SFT:

- `model.safetensors` — ~4.6 GB of updated weights
- Tokenizer files — needed for encoding/decoding
- `config.json` — confirms Llama architecture (16 layers, 2048 hidden size, 32 attention heads)

---

#### `chatbot.py` — Fine-Tuned Inference

Minimal script that loads `./f1-llama3-local` and runs text generation. Use this to test whether fine-tuning internalized F1 facts.

---

#### `norag_model.py` — Vanilla Baseline

Loads the **base** `meta-llama/Llama-3.2-1B-Instruct` with no retrieval and no fine-tuning. Asks a sample F1 question to demonstrate pre-training limitations.

---

## Dataset

### Source

All data originates from the **Ergast Developer API** (mirrored at `https://api.jolpi.ca/ergast/f1`), a free, community-maintained REST API for Formula 1 results.

### Question Categories

| Category | Example Instruction |
|----------|---------------------|
| Race results | *"What was the finishing position of Lewis Hamilton in the 2020 Bahrain Grand Prix?"* |
| Race winners | *"Who won the 2019 Monaco Grand Prix?"* |
| Fastest laps | *"What was the fastest lap in the 2010 Bahrain Grand Prix?"* |
| Qualifying times | *"What were the qualifying times for Carlos Sainz at the 2019 United States Grand Prix?"* |
| Qualifying positions | *"What was the qualifying position of Max Verstappen at the 2021 Abu Dhabi Grand Prix?"* |
| Driver championships | *"Who won the Formula 1 World Championship in 2021?"* |
| Constructor championships | *"Who won the Constructors' Championship in 2022?"* |
| Career aggregates | *"How many wins does Lewis Hamilton have in Formula 1?"* |
| Season aggregates | *"How many podiums did Red Bull have in 2023?"* |

### Regenerating the Dataset

```bash
python chatbot_finetune_dataset_generator.py
```

This makes thousands of API calls and can take **30+ minutes**. The script includes retry logic for rate limits.

---

## Setup & Installation

### Prerequisites

- Python 3.10+
- ~8 GB RAM minimum (16 GB recommended)
- GPU strongly recommended for fine-tuning (CUDA or Apple MPS)
- Hugging Face account with access to [Llama 3.2](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Hugging Face Authentication

All scripts that load Llama models call `login(token="")`. Before running, set your token using **one** of:

```bash
# Option A: environment variable (recommended)
export HF_TOKEN="your_huggingface_token_here"

# Option B: fill in the token string in each script
# login(token="hf_...")
```

Request model access at the [Llama 3.2 model page](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) before downloading.

---

## Running the Project

### 1. Generate the Dataset (optional if JSON already present)

```bash
python chatbot_finetune_dataset_generator.py
```

### 2. RAG Pipeline

```bash
# Build the FAISS index (once)
python vector_store_builder.py

# Run the RAG chatbot
python chatbot_rag.py
```

Edit the query at the bottom of `chatbot_rag.py`:

```python
chatbot.run("Give me the qualifying times of Carlos Sainz at the 2019 US Grand Prix")
```

### 3. Fine-Tuning Pipeline

Update paths in `chatbot_finetuning.py` for local execution:

```python
dataset = load_dataset("json", data_files="f1_llama_dataset_all_data.json", split="train")
# ...
output_dir = "./f1-llama3-finetuned"
final_model_dir = "./f1-llama3-local"
```

Then train:

```bash
python chatbot_finetuning.py
```

Test the fine-tuned model:

```bash
python chatbot.py
```

### 4. Baseline (No Adaptation)

```bash
python norag_model.py
```

Compare its output on the same questions you ask the RAG and fine-tuned chatbots.

---

## Architecture Deep Dive

### RAG Chain Internals

```
User: "Give me the qualifying times of Carlos Sainz at the 2019 US Grand Prix"
                          │
                          ▼
              ┌───────────────────────┐
              │ HuggingFaceEmbeddings │
              │ (all-MiniLM-L6-v2)    │
              └───────────┬───────────┘
                          │ query vector
                          ▼
              ┌───────────────────────┐
              │ FAISS similarity k=1  │
              │ Returns best Q&A doc  │
              └───────────┬───────────┘
                          │ context
                          ▼
              ┌───────────────────────┐
              │ Prompt:               │
              │ {retrieved Q&A block} │
              │                       │
              │ Q: {user question}    │
              │ A:                    │
              └───────────┬───────────┘
                          ▼
              ┌───────────────────────┐
              │ Llama 3.2 1B Instruct │
              │ (base weights)        │
              └───────────┬───────────┘
                          ▼
              Parse Q:/A: blocks → print answer
```

### Fine-Tuning Flow

```
f1_llama_dataset_all_data.json
          │
          ▼ map(format)
┌─────────────────────┐
│ prompt: instruction │
│ completion: output  │
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│ SFTTrainer          │
│ - 1 epoch           │
│ - lr = 2e-4         │
│ - batch = 1         │
│ - grad accum = 4    │
└─────────┬───────────┘
          ▼
f1-llama3-local/model.safetensors
          │
          ▼
chatbot.py → direct generation (no retrieval)
```

---

## RAG vs Fine-Tuning Comparison

### Expected Behavioral Differences

| Dimension | RAG (`chatbot_rag.py`) | Fine-Tuning (`chatbot.py`) | Baseline (`norag_model.py`) |
|-----------|------------------------|----------------------------|----------------------------|
| Factual accuracy on trained facts | High (if retrieval hits) | High (if seen during training) | Low / hallucinated |
| Answers about unseen new races | ✅ Add to index only | ❌ Requires retraining | ❌ |
| Inference latency | Higher (embed + retrieve + generate) | Lower (generate only) | Lowest |
| GPU needed at inference | Optional (CPU viable) | Optional (CPU viable) | Optional |
| GPU needed for setup | No (index build is CPU-friendly) | Yes (training) | No |
| Interpretability | Retrieved doc is inspectable | Opaque (in weights) | N/A |
| Storage | Index (~55 MB) + base model | Fine-tuned model (~4.6 GB) | Base model only |

### Evaluation Suggestions

To systematically compare the two approaches, ask the **same question** across all three scripts:

1. **Specific fact:** *"What were the qualifying times for Carlos Sainz at the 2019 United States Grand Prix?"*
2. **Aggregate stat:** *"How many championships has Lewis Hamilton won?"*
3. **Obscure fact:** *"Who finished 8th in the 1954 French Grand Prix?"*
4. **Out-of-domain:** *"Who won the 2025 Monaco Grand Prix?"* (tests hallucination vs. graceful failure)

Record whether each pipeline returns the correct answer, a plausible hallucination, or a refusal.

---

## Design Decisions & Trade-offs

| Decision | Rationale |
|----------|-----------|
| **Llama 3.2 1B Instruct** | Small enough to fine-tune on consumer/Kaggle GPUs; instruction-tuned variant follows Q&A format |
| **all-MiniLM-L6-v2 embeddings** | Lightweight, fast, strong baseline for semantic search; 384 dims keeps FAISS index small |
| **FAISS k=1 retrieval** | Simplest setup; one best-match document. Increasing `k` may help ambiguous queries but adds prompt noise |
| **Q/A formatted documents** | Retrieval returns complete factual pairs, not fragmented chunks |
| **Custom answer parser in RAG** | Llama may echo the full context; parser extracts the matching `A:` line for clean output |
| **1 training epoch** | Balances learning F1 facts vs. overfitting/memorization on 32K examples |
| **Alpaca-style JSON format** | Standard, tooling-friendly format compatible with TRL SFTTrainer |
| **Ergast API as source** | Free, structured, comprehensive historical F1 data with no manual labeling |

---

## GitHub Deployment Notes

### Large Files

| Asset | Size | GitHub Strategy |
|-------|------|-----------------|
| `f1_llama_dataset_all_data.json` | ~6.6 MB | ✅ Commit directly |
| `faiss_index/` | ~55 MB | ✅ Commit directly (or regenerate) |
| `f1-llama3-local/model.safetensors` | ~4.6 GB | ❌ Too large — use [Git LFS](https://git-lfs.github.com/) or [Hugging Face Hub](https://huggingface.co/docs/hub/en/models-uploading) |

The included `.gitignore` excludes `model.safetensors` by default. Upload your fine-tuned checkpoint to Hugging Face and document the repo ID in this README if you publish it.

### Initializing the Repository

```bash
cd "RAG vs Finetuning"
git init
git add .
git commit -m "Add RAG vs Fine-Tuning F1 chatbot comparison project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

### Security

All Hugging Face tokens have been replaced with empty strings (`login(token="")`). **Never commit real API keys.** Use environment variables or `huggingface-cli login` locally.

If a token was previously committed, rotate it immediately at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

---

## References & Further Reading

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)
- [LangChain RetrievalQA Documentation](https://python.langchain.com/docs/modules/chains/popular/vector_db_qa/)
- [TRL Supervised Fine-Tuning Trainer](https://huggingface.co/docs/trl/sft_trainer)
- [Meta Llama 3.2 Model Card](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)
- [Ergast F1 API Documentation](https://ergast.com/mrd/)
- [FAISS: A Library for Efficient Similarity Search](https://github.com/facebookresearch/faiss)
- [Sentence-Transformers all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

---

## License & Attribution

- **Ergast/Jolpica F1 API data** — used under their terms of service for non-commercial/educational purposes
- **Llama 3.2** — subject to [Meta's Llama license](https://llama.meta.com/llama3/license/)
- **Code in this repository** — created for educational comparison of RAG vs. fine-tuning techniques

---

*Built as an empirical study of domain adaptation strategies for LLMs, using Formula 1 as a structured, verifiable knowledge domain.*
