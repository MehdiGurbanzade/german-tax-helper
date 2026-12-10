# Roadmap: German tax and bureaucracy helper

Team: Richard Sterk, Mehdi Gurbanzade

## What we are building

A local web app. You paste an official letter (or upload a PDF) or describe your situation, and the app explains it in plain language, in German or English. Every statement points to the exact paragraph it is based on, for example `§ 152 Abs. 1 AO`, and you can open the original law text.

We use a small open model in Ollama and give it the right law paragraphs at question time (RAG). This way the citations come from real law text and can be checked, and the model doesn't have to remember paragraph numbers. On top of that we fine-tune the small model on Colab so it follows our answer and citation format better, and we show that training in the presentation.

The app explains, it does not give tax advice. Only a Steuerberater may do that, so the UI shows a short disclaimer.

## What the course asks for

From the Project Details page of the course:

* An LLM based system in Python that does something meaningful.
* At least two of: RAG, LLM based data analysis, multi-step LLM pipeline, fine-tuning. For fine-tuning, a design is enough; actually training it is extra depth (bonus).
* No external APIs or services that need registration or a paid account. The app runs locally.
* Grading in three equal parts: functionality (runs end to end, setup instructions work), code quality (coding guidelines), presentation (trade-offs, what broke, how we fixed it).
* The system must run with exactly the features we present. Nothing we show may be fake, and features we don't show don't count.
* Coding guidelines: no god files, one job per function, clear names, no commented-out code, comments explain why, no hardcoded model names or paths (use `.env`).

We cover three of the four techniques: RAG, a multi-step pipeline, and fine-tuning (trained, not only designed).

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
| 2 | Prompting | system prompts, structured output with pydantic (step 1), synthetic training data with a teacher model and validation |
| 3 | Chatbots and tool calling | chat history for follow-up questions |
| 4 | Embedding based retrieval | sentence-transformers, Qdrant, chunking, RAG prompt with numbered sources, precision@k / recall@k |
| 5 | Agents | ADK `LlmAgent`, `Runner`, `LiteLlm` with Ollama |
| 6 | LLM pipelines | ADK workflow, hard checks, LLM judge, feedback loop with max iterations |
| 9 | Multimodal pipelines | (stretch) photo of a letter read by a vision model |
| 10 | Finetuning | QLoRA with Unsloth on Colab, LoRA rank and target modules |
| 11 | Alignment | honesty: say "I don't know" when nothing relevant is found, no advice |

## Fine-tuning (trained on Colab)

The idea is teacher and student: a big model writes good example answers, and our small model learns from them.

1. Questions: for a few hundred law paragraphs, an LLM writes a realistic question or letter snippet a citizen could have, half in German, half in English (synthetic data, Session 2).
2. Teacher answers: on Colab we run our own RAG pipeline with a big model (for example `qwen3:14b`) and save the answers.
3. Filter: we keep only answers that pass our citation check and the judge. Target: 300 to 500 examples.
4. Training: QLoRA with Unsloth on the small model (for example Qwen3 4B), all-linear, rank 16, one or two epochs, on a Colab T4 or L4.
5. Back to local: export as GGUF, load into Ollama with `ollama create`, and switch `LLM_MODEL` in `.env`. The app itself still runs fully local.
6. Comparison on our test set, base model vs. fine-tuned: share of answers that pass the citation check, judge score, number of second rounds, time per answer.

Why fine-tune when we already have RAG: RAG brings the facts, fine-tuning brings the behaviour. Small models often ignore the citation format, mix languages or write like a lawyer. That is what training should fix.

Whatever the comparison shows, we present it honestly. If the fine-tuned model isn't better, that is a result too, and the app works with both (one line in `.env`).

## Timeline

Presentation is on 16.12. Final code goes to Moodle by 14.01.2027.

| Day | Mehdi | Richard |
|---|---|---|
| Thu 10.12. | repo, setup, Colab check | setup on the Mac (README), `check_setup.py` all OK |
| Fri 11.12. | law download and chunking, index, retrieval, test set | Streamlit skeleton: text input, PDF upload, language switch |
| Sat 12.12. | script for synthetic training questions | analysis step (structured output) |
| Sun 13.12. | teacher answers on Colab, filtering | explain step and citation check (together with Mehdi) |
| Mon 14.12. | QLoRA training on Colab, GGUF export, import into Ollama | judge loop, streaming output in the UI, demo letters |
| Tue 15.12. | base vs. fine-tuned comparison | full run from a clean clone on the Mac, feature freeze |
| Wed 16.12. | presentation | presentation |

Until 14.01.: code quality, docs, tests. No new features that we didn't present.

The fine-tuning depends on the pipeline working by Sunday. If that slips, we move training to Monday evening and do the comparison on Tuesday morning.

## Test set

15 to 20 questions or letter snippets in German and English, each with the paragraph(s) we expect, for example "I got a Verspätungszuschlag, why?" with `§ 152 AO`. These are never used for training. We use them to:

* measure retrieval (is the right § in the top 5?)
* compare models, embedding models, and base vs. fine-tuned
* check that changes don't make things worse

## Models

Everything is configured in `.env`, nothing hardcoded.

* LLM: start with `gemma3` (used in the course ADK sessions) and test `qwen3:4b`. On Mehdi's laptop (4 GB GPU) `gemma3` writes about 15 tokens per second, so an answer takes 20 to 40 s; `qwen3:4b` fits the GPU fully and should be faster. On Richard's MacBook M1, Ollama uses the Apple GPU. With 8 GB of RAM we stay with 4B models, with 16 GB an 8B model is also possible.
* Embeddings: a multilingual model, because the laws are German but questions can be English. Candidates: `intfloat/multilingual-e5-small`, `paraphrase-multilingual-MiniLM-L12-v2`. The test set decides.

## Google Colab

Mehdi has Colab Pro (about 85 compute units). We use it only for things that happen before the app runs:

* teacher answers with a big model
* QLoRA training
* evaluations with many settings

The app never calls Colab. The trained model is downloaded and runs in Ollama on our own machines, as the course rules require.

## Code and data

* Code lives in a private GitHub repo.
* No real tax data in the repo. For demos and tests we use made-up letters, or our own letters with names, addresses, tax ID and bank details removed. The training data is synthetic (generated from the law texts), not letters.
