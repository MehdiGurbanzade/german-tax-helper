# Roadmap: German tax and bureaucracy helper

Team: Richard Sterk, Mehdi Gurbanzade

## What we are building

A local web app. You ask a question about German tax or bureaucracy, and the app answers in plain German. Every statement points to the exact paragraph it is based on, for example `§ 152 Abs. 1 AO`, and you can open the original law text.

We use a small open model in Ollama and give it the right law paragraphs at question time (RAG). This way the citations come from real law text and can be checked, and the model doesn't have to remember paragraph numbers.

The app explains, it does not give tax advice. Only a Steuerberater may do that, so the page shows a one-line note that says so.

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
question (German)
      |
 1. Search       hybrid search over the law paragraphs:
                 embeddings (Qdrant) + BM25 for exact terms like "§ 152",
                 the 6 best paragraphs go to the model
      |
 2. Write        LLM writes the plain-language answer in German,
                 only from those paragraphs, with [§ ...] citations
      |
 3. Check        Python: is every cited paragraph really one of the 6?
                 LLM judge (structured output with pydantic): is every statement backed?
                 if not: write again with the feedback (at most 2 rounds)
      |
 answer + citations + original law text in the UI
```

We started with a bigger version (an extra analysis step, PDF upload, a number check, Google ADK).
It was slower and harder to explain, so we cut it down to these three steps in plain Python.

Laws (official XML from gesetze-im-internet.de, downloaded by a script). We started with the four
core laws (AO, EStG, UStG, VwVfG) and then added the federal laws people ask about most often:

| Area | Laws |
|---|---|
| Tax procedure | AO |
| Income tax | EStG, EStDV, LStDV |
| Other taxes | UStG, KStG, KraftStG |
| Administrative procedure | VwVfG, VwZG |
| Registration, ID, citizenship | BMG, PAuswG, StAG |
| Residence and work of foreigners | AufenthG, BeschV |

The folder names on the site are in `LAWS` in `.env`. State laws (e.g. church tax) are not on the
federal site.

Each paragraph (§) is one chunk. Long paragraphs are split by Absatz, so a citation can say `§ 9 Abs. 1 EStG`.

The law texts are German, so the app works in German: an English question finds the German law text less reliably. We first had an English/German switch and took it out; it may come back later. The embedding model is multilingual, so an English question still works.

## How the parts match the course sessions

| Session | Topic | Where we use it |
|---|---|---|
| 1 | Getting started with LLMs | Ollama, choosing a small model |
| 2 | Prompting | system prompts, structured output with pydantic (judge) |
| 4 | Embedding based retrieval | sentence-transformers, Qdrant, chunking, RAG prompt with labelled sources, recall@k and MRR on a test set |
| 6 | LLM pipelines | search, write, hard check, LLM judge, feedback loop with max iterations |
| 11 | Alignment | honesty: say "I don't know" when nothing relevant is found, no advice |

## Timeline

Presentation is on 16.12. Final code goes to Moodle by 14.01.2027.

| Day | Mehdi | Richard |
|---|---|---|
| Thu 10.12. | repo, setup ✅ | setup on the Mac (README), `check_setup.py` all OK |
| Fri 11.12. | law download and chunking, index, retrieval, test set, pipeline ✅ | |
| Sat 12.12. | Streamlit app ✅ | run the app on the Mac from a clean clone |
| Sun 13.12. | evaluation results for the slides | demo questions, UI feedback |
| Mon 14.12. | simpler pipeline ✅, evaluation, slides | slides |
| Tue 15.12. | full run from a clean clone, feature freeze, rehearsal | full run on the Mac, rehearsal |
| Wed 16.12. | presentation | presentation |

Until 14.01.: code quality, docs, tests. No new features that we didn't present.

## Test set

21 questions in German and English, each with the paragraph(s) we expect, for example "I got a Verspätungszuschlag, why?" with `§ 152 AO`. We use them only to measure, never as examples in prompts:

* measure retrieval (is the right § in the top 5?)
* compare models and pipeline versions
* check that changes don't make things worse

## Models

Everything is configured in `.env`, nothing hardcoded.

* LLM: the 27B model on the course server writes the answers; `qwen3:4b-instruct` in Ollama judges them and writes when the server can't answer. Against `gemma3` on the 21 test questions it found the expected paragraph in 67 % instead of 52 % of the cases, and took 39 s per answer instead of 99 s on Mehdi's laptop (4 GB GPU). On Richard's MacBook M1 (8 GB) 4B models are the limit.
* Judge: the same local model, so one model in `.env` is enough.
* Embeddings: `BAAI/bge-m3`, multilingual, because the laws are German but questions can be English.

## Code and data

* No real tax data in the repo. For demos and tests we use made-up questions.
