# Intelligent Healthcare Assistant

[![CI](https://github.com/ananyaa089/intelligent-healthcare-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/ananyaa089/intelligent-healthcare-assistant/actions/workflows/ci.yml)

A retrieval-augmented generation (RAG) system that answers medical questions by
combining semantic search with LLM-based synthesis, built with safety guardrails
appropriate for a medical domain.

**Live demo:** https://intelligent-healthcare-assistant.vercel.app/

> Hosted on a free-tier backend that sleeps after 15 minutes of inactivity -
> the first request may take 30–50s to wake it up. Give it a moment on first load.

## What it does

Given a medical question, the system:
1. Embeds the query and searches a FAISS index of ~16,000 Q&A pairs from the
   [MedQuAD](https://github.com/abachaa/MedQuAD) dataset for the closest matches
2. Checks a confidence threshold on the retrieval score (cosine similarity, default 0.50).
   If nothing matches well enough, it returns a safe fallback ("consult a healthcare
   professional") instead of guessing
3. If confidence is high enough, feeds the retrieved context into gpt-oss-120b
   (via Groq) to generate a synthesized, plain-language answer grounded in that
   context, rather than just returning the raw closest match
4. Returns the answer along with its sources, a confidence label (low / medium / high),
   and a `generated_by` field showing whether the answer came from the LLM or from a
   retrieval fallback, so the response isn't a black box

The system prompt explicitly restricts the model from providing diagnoses, dosage
instructions, or personalized treatment advice.

## Architecture

```
User query
   │
   ▼
React frontend (Vite)
   │  POST /ask
   ▼
FastAPI backend
   │
   ├─► fastembed (all-MiniLM-L6-v2) → embed query
   ├─► FAISS index search → top-k matches + similarity scores
   ├─► confidence check → fallback if below threshold
   └─► Groq (gpt-oss-120b) → generate grounded answer
   │
   ▼
Response: { answer, sources, confidence, generated_by, disclaimer }
```

## Tech stack

- **Backend:** FastAPI, FAISS, fastembed (all-MiniLM-L6-v2 embeddings), Groq API
- **Frontend:** React, Vite
- **Testing / CI:** pytest, GitHub Actions
- **Deployment:** Docker, Render (backend), Vercel (frontend)

## Why the confidence threshold matters

For a general-purpose chatbot, always generating *some* answer is fine. For a medical
one, confidently answering a question the underlying dataset has no good match for is
actively harmful. The threshold check exists specifically to catch that case and defer
to "talk to a professional" instead of letting the LLM improvise from weak context.
The 0.50 default was chosen from the threshold sweep in the Evaluation section below,
not guessed.

## Evaluation

I evaluated retrieval on 40 questions sampled from MedQuAD (fixed seed), paraphrased with
an LLM and manually reviewed, plus 30 off-topic questions (20 general, 10 medical-adjacent).
Intervals are 95% Wilson intervals. The script and question sets are in `eval_retrieval.py`
and `eval/`.

| Metric | Same entry | Same condition |
| --- | --- | --- |
| hit@1 | 38% (24–53%) | 74% (58–85%) |
| hit@3 | 62% (47–76%) | 87% (73–94%) |
| hit@5 | 68% (52–80%) | 97% (87–100%) |

"Same entry" means the exact MedQuAD entry (or a duplicate with an identical answer) was
retrieved. "Same condition" means a retrieved question is about the same disease, even if
it is a different question type. Retrieval almost always finds the right condition. Most
misses return a different question type for the same condition (for example "what is X"
instead of "how common is X"), and a few rare-disease queries retrieve a related but wrong
condition.

**Confidence threshold.** I swept the threshold from 0.30 to 0.60 on these question sets:

| Threshold | In-scope wrongly refused | Off-topic correctly refused |
| --- | --- | --- |
| 0.40 | 0% | 73% |
| 0.45 | 0% | 90% |
| **0.50 (default)** | **0%** | **97%** |
| 0.55 | 0% | 100% |
| 0.60 | 5% | 100% |

I raised the default from 0.45 to 0.50. Higher values start refusing valid questions, and
real user queries are likely to score lower than my paraphrased test questions.

## Testing and CI

17 pytest tests run on every push and pull request via GitHub Actions, along with a
frontend build check. The LLM and vector index are mocked, so the tests are fast and need
no API key. They cover:

- Confidence-threshold boundaries (just below and exactly at the cutoff)
- The safe fallback, including a check that the LLM is never called on low confidence
- Graceful degradation when the LLM call fails or no API key is configured
- A disclaimer on every response
- Input validation (empty, whitespace, missing or wrongly typed fields)
- Retrieval mapping and context formatting

## Engineering notes

- The Groq model is set through the `GROQ_MODEL` environment variable, which made it easy
  to migrate when Groq retired the model I originally used (Llama 3.3 70B).
- If generation fails, the API falls back to the top retrieved answer and reports it with
  `generated_by: "retrieval_fallback"` instead of failing silently.

## Limitations

- Answers come only from MedQuAD, so anything outside that dataset triggers the fallback.
- Retrieval matches the condition well but sometimes returns the wrong question type
  (for example a definition instead of a treatment).
- The evaluation paraphrases keep the disease name, so real user queries will be harder.
  Only 30 off-topic questions were tested.
- The LLM is instructed to answer only from the retrieved context, but it can still make
  mistakes.

## Disclaimer

This project provides general health information for educational purposes and is not
a substitute for professional medical advice, diagnosis, or treatment.
