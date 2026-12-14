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
ollama pull qwen3:4b-instruct
```

`qwen3:4b-instruct` is about 2.5 GB. In our evaluation it found and cited the right paragraphs more often than `gemma3` and answered about 2.5 times faster. Ollama runs in the background after installing it. You can check it with `ollama list`.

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

### Big models on the course server

The course provides `qwen3-8-27b` on an OpenAI-compatible server at FH Kiel (no VPN needed). Put the group's key into `.env` as `SERVER_BASE_URL` and `SERVER_API_KEY`, and write a model on that server as `server/<name>`. The app runs fine without it. We use it as the judge in the evaluation, because a 4B model judging its own answers approves almost everything:

```bash
JUDGE_MODEL=server/qwen3-8-27b python -m eval.evaluate_pipeline --tag judge27b
```

`python check_setup.py` also checks that the server is reachable and offers the model. It only lists the models and sends no test request, because a request to a model that is not loaded blocks a shared GPU for minutes.


## Running the app

```bash
streamlit run app.py
```

It opens in the browser at http://localhost:8501. Paste a letter, upload a PDF or pick an example, choose the answer language and press *Explain*. Below the answer the app shows which checks passed and the law texts it used, cited ones first. The first start loads the embedding model and takes a minute.

To try the PDF upload, use [demo/finanzamt_verspaetungszuschlag.pdf](demo/finanzamt_verspaetungszuschlag.pdf), a made-up notice about a late filing surcharge.

Only one program can open the search index at a time (Qdrant runs inside the process), so stop the app before running an evaluation.

### Faster answers on a small GPU

On a GPU with 4 GB the model and its context don't fit completely, so part of the model runs on the CPU. Two Ollama settings keep the attention cache in 8 bit, which leaves room for more of the model on the GPU. In our evaluation the average time per question went from 57 s to 48 s with the same results. Set them once and restart Ollama:

```powershell
# Windows (PowerShell), then quit Ollama in the tray and start it again
[Environment]::SetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "q8_0", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "1", "User")
```

```bash
# macOS, then quit Ollama in the menu bar and start it again
launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0
launchctl setenv OLLAMA_FLASH_ATTENTION 1
```

## Folder structure

```
project/
  app.py                  Streamlit UI
  check_setup.py          checks Python, packages, Ollama and the models
  taxhelper/
    config.py             reads .env
    laws.py               downloads the law XML and splits it into citable chunks
    build_index.py        embeddings + Qdrant index
    embeddings.py         the embedding model
    retrieval.py          hybrid search (embeddings + BM25)
    pipeline.py           ADK workflow: analyse, retrieve, explain, check, judge
    service.py            runs the workflow for one question, used by the app and the evaluation
    models.py             model names from .env -> local Ollama or the course server
    schemas.py            pydantic structures the LLM steps return
    prompts.py            all prompts in one place
    citations.py          finds and checks [§ ...] citations
    numbers.py            checks that numbers in the answer are in the cited law text
    documents.py          text of an uploaded PDF
  eval/
    questions.json        test questions with expected paragraphs and key facts
    holdout_questions.json  only run at the very end
    evaluate_retrieval.py search scores
    evaluate_pipeline.py  full pipeline scores
  demo/                   made-up letter for trying the PDF upload
  data/                   downloaded laws and the search index (not in git)
```

## Law texts

The laws come from [gesetze-im-internet.de](https://www.gesetze-im-internet.de), the official site of the Federal Ministry of Justice. The XML files are downloaded by the script and are not stored in the repo.
