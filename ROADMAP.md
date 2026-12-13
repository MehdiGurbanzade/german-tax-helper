# Roadmap: German tax and bureaucracy helper

Team: Richard Sterk, Mehdi Gurbanzade

## What we are building

A local web app. You paste an official letter (or upload a PDF) or describe your situation, and the app explains it in plain language, in German or English. Every statement points to the exact paragraph it is based on, for example `§ 152 Abs. 1 AO`, and you can open the original law text.

We use a small open model in Ollama and give it the right law paragraphs at question time (RAG). This way the citations come from real law text and can be checked, and the model doesn't have to remember paragraph numbers.

The app explains, it does not give tax advice. Only a Steuerberater may do that, so the UI shows a short disclaimer.

## What the course asks for

From the Project Details page of the course:

* An LLM based system in Python that does something meaningful.
* At least two of the techniques from the course, for example RAG, LLM based data analysis or a multi-step LLM pipeline.
* No external APIs or services that need registration or a paid account. The app runs locally.
* Grading in three equal parts: functionality (runs end to end, setup instructions work), code quality (coding guidelines), presentation (trade-offs, what broke, how we fixed it).
* The system must run with exactly the features we present. Nothing we show may be fake, and features we don't show don't count.
* Coding guidelines: no god files, one job per function, clear names, no commented-out code, comments explain why, no hardcoded model names or paths (use `.env`).

We implement two of them: RAG and a multi-step pipeline.

## Architecture

```
letter / question  +  answer language (DE / EN)
      |
 1. Analyse      LLM with structured output (pydantic):
                 type of letter, authority, deadlines, amounts,
                 legal terms, search queries
      |
 2. Retrieve     hybrid search over the law paragraphs:
                 embeddings (Qdrant) + BM25 for exact terms like "§ 152"
      |
 3. Explain      LLM writes the plain-language answer in the chosen language,
                 only from the retrieved paragraphs, with [§ ...] citations
      |
 4. Check        Python: is every cited paragraph really in the retrieved set?
                 LLM judge: is the answer supported by the text?
                 if not: one more round with the feedback (max 2)
      |
 answer + citations + original text in the UI
```

Laws for the first version (official XML from gesetze-im-internet.de, downloaded by a script):

| Law | What it covers | Download path |
|---|---|---|
| AO | tax procedure: assessments, deadlines, objections, late fees | `ao_1977` |
| EStG | income tax: deductions, home office, commuting | `estg` |
| UStG | VAT | `ustg_1980` |
| VwVfG | general administrative procedure: notices, hearings, deadlines | `vwvfg` |

Each paragraph (§) is one chunk. Long paragraphs are split by Absatz, so a citation can say `§ 9 Abs. 1 EStG`.

The law texts are German. Questions can be German or English, so we use a multilingual embedding model, and the answer language is a switch in the UI.

## How the parts match the course sessions

| Session | Topic | Where we use it |
|---|---|---|
| 1 | Getting started with LLMs | Ollama, OpenAI compatible API, choosing a small model |
| 2 | Prompting | system prompts, structured output with pydantic (step 1) |
| 4 | Embedding based retrieval | sentence-transformers, Qdrant, chunking, RAG prompt with labelled sources, recall@k and MRR on a test set |
| 5 | Agents | ADK `LlmAgent`, `Runner`, `LiteLlm` with Ollama |
| 6 | LLM pipelines | ADK workflow, hard checks, LLM judge, feedback loop with max iterations |
| 11 | Alignment | honesty: say "I don't know" when nothing relevant is found, no advice |

## Timeline

Presentation is on 16.12. Final code goes to Moodle by 14.01.2027.

| Day | Mehdi | Richard |
|---|---|---|
| Thu 10.12. | repo, setup ✅ | setup on the Mac (README), `check_setup.py` all OK |
| Fri 11.12. | law download and chunking, index, retrieval, test set, pipeline ✅ | |
| Sat 12.12. | Streamlit app ✅, course server as judge ✅ | run the app on the Mac from a clean clone |
| Sun 13.12. | evaluation results for the slides | demo letters, UI feedback |
| Mon 14.12. | holdout evaluation, slides | slides |
| Tue 15.12. | full run from a clean clone, feature freeze, rehearsal | full run on the Mac, rehearsal |
| Wed 16.12. | presentation | presentation |

Until 14.01.: code quality, docs, tests. No new features that we didn't present.

## Test set

15 to 20 questions or letter snippets in German and English, each with the paragraph(s) we expect, for example "I got a Verspätungszuschlag, why?" with `§ 152 AO`. We use them only to measure, never as examples in prompts:

* measure retrieval (is the right § in the top 5?)
* compare models, embedding models and judges
* check that changes don't make things worse

## Models

Everything is configured in `.env`, nothing hardcoded.

* LLM: `qwen3:4b-instruct`. Against `gemma3` on the 21 test questions it found the expected paragraph in 67 % instead of 52 % of the cases, and took 39 s per answer instead of 99 s on Mehdi's laptop (4 GB GPU). On Richard's MacBook M1 (8 GB) 4B models are the limit.
* Judge: the app uses the local model. In the evaluation we use `qwen3-8-27b` on the course server: the 4B model judging its own answers approved 86 % of them, the 27B judge 43 %, and its feedback raised the share of answers with the right key facts from 48 % to 62 %. The app stays on Ollama, because the course rules ask for models on infrastructure we control, and the shared server allows only about 1000 tokens per minute per group.
* Embeddings: `BAAI/bge-m3`, multilingual, because the laws are German but questions can be English.

## Code and data

* Code lives in a private GitHub repo.
* No real tax data in the repo. For demos and tests we use made-up letters, or our own letters with names, addresses, tax ID and bank details removed.
