# German tax and bureaucracy helper

Explains official German letters and tax rules in plain language and cites the exact legal paragraphs. Runs fully local with Ollama.

Course project for Generative AI (FH Kiel, WiSe 26/27), Richard Sterk and Mehdi Gurbanzade. The plan, architecture and timeline are in [ROADMAP.md](ROADMAP.md).

> This tool explains letters and laws. It is not tax advice.

## Setup

Works on Windows, macOS (also Apple Silicon like the M1) and Linux. On a Mac, use `python3` where this README says `python`.

### 1. Install the tools

* Python 3.11 or newer
* [Ollama](https://ollama.com/download)
* Git

### 2. Get the models

```bash
ollama pull gemma3
ollama pull qwen3:4b
```

`gemma3` is about 3.3 GB and `qwen3:4b` about 2.5 GB. Ollama runs in the background after installing it. You can check it with `ollama list`.

### 3. Create the Python environment

From the project folder:

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

Install the packages:

```bash
pip install -r requirements.txt
```

### 4. Settings

Copy `.env.example` to `.env`. The defaults work if Ollama runs on the same machine. If your computer is slow, change `LLM_MODEL` to a smaller model here. Model names are never written in the code.

### 5. Check the setup

```bash
python check_setup.py
```

It checks the Python version, the packages, the connection to Ollama, and whether the models from `.env` are pulled. If everything says OK, you're ready.

## Building the search index

Once, and again after changing `LAWS` or `EMBEDDING_MODEL` in `.env`:

```bash
python -m taxhelper.build_index
```

It downloads the laws into `data/laws/`, splits them into about 3 000 chunks and stores their embeddings in `data/qdrant/`. The first run also downloads the embedding model (about 2.3 GB for `BAAI/bge-m3`) and takes a few minutes.

## Evaluation

```bash
python -m eval.evaluate_retrieval            # search only, fast
python -m eval.evaluate_pipeline --limit 3   # full pipeline with the LLM, about 1 to 2 min per question
```

The pipeline evaluation saves its results to `eval/results/<model>.json`. To compare models, change `LLM_MODEL` and `JUDGE_MODEL` in `.env` and run it again.

### Faster experiments with a Colab GPU

For development only (the final app always uses a local Ollama):

* [colab/ollama_server.ipynb](colab/ollama_server.ipynb) runs Ollama on a Colab GPU behind a temporary tunnel. Put the printed URL into `.env` as `OLLAMA_BASE_URL`, then run the evaluation locally as usual. The LLM runs on Colab, the search runs on your machine.
* [colab/run_eval.ipynb](colab/run_eval.ipynb) runs the whole evaluation on Colab and downloads the results.

## Running the app

The Streamlit UI is the next step (see the timeline in the roadmap):

```bash
streamlit run app.py
```

## Planned folder structure

```
project/
  app.py                  Streamlit UI
  taxhelper/
    config.py             reads .env
    laws.py               download and parse the law XML into paragraphs
    build_index.py        embeddings + Qdrant index
    retrieval.py          hybrid search (embeddings + BM25)
    pipeline.py           ADK workflow: analyse, retrieve, explain, check
    citations.py          finds and checks [§ ...] citations
    prompts.py            all prompts in one place
  eval/
    questions.json        test questions with expected paragraphs
    evaluate.py           retrieval and citation scores
  finetuning/
    make_dataset.py       synthetic questions and teacher answers
    train_qlora.ipynb     QLoRA training, runs on Google Colab
    Modelfile             loads the trained GGUF into Ollama
  data/                   downloaded laws and index (not in git)
```

## Law texts

The laws come from [gesetze-im-internet.de](https://www.gesetze-im-internet.de), the official site of the Federal Ministry of Justice. The XML files are downloaded by the script and are not stored in the repo.
