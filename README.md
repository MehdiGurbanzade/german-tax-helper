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

## Running the app

Coming in the next days (see the timeline in the roadmap). The plan is:

```bash
python -m taxhelper.build_index   # downloads the laws once and builds the search index
streamlit run app.py              # opens the app in the browser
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
