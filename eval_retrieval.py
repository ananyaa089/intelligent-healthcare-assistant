"""
Retrieval evaluation for the Intelligent Healthcare Assistant.

Run from the repo root (same place you run the backend from), after the index exists.

Step 1: build the question sets
    python eval_retrieval.py make            # blank paraphrase column, you fill it in by hand
    python eval_retrieval.py make --auto     # paraphrases drafted with Groq (needs GROQ_API_KEY), you review them

Step 2: edit eval/in_scope.csv so every row has a paraphrase, and add a few of your own
        out-of-scope questions to eval/out_of_scope.csv if you like.

Step 3: run the evaluation
    python eval_retrieval.py run

It prints markdown tables and saves them to eval/results.md for your README.
"""

import argparse
import csv
import json
import math
import os
import random
import re
import sys
from pathlib import Path

import faiss
import numpy as np
from fastembed import TextEmbedding

INDEX_DIR = "index_data"
EMB_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EVAL_DIR = Path("eval")
IN_SCOPE_CSV = EVAL_DIR / "in_scope.csv"
OUT_SCOPE_CSV = EVAL_DIR / "out_of_scope.csv"
RESULTS_MD = EVAL_DIR / "results.md"

N_IN_SCOPE = 40
SEED = 42
TOP_K = 5
THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
CURRENT_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.45"))

# Questions the dataset should NOT be able to answer. Add your own to the CSV.
DEFAULT_OUT_OF_SCOPE = [
    "Who won the cricket world cup in 2011?",
    "How do I fix a laptop that won't turn on?",
    "What is the best recipe for butter chicken?",
    "How do I write a for loop in Python?",
    "What is the capital of Australia?",
    "Can you recommend a good movie for tonight?",
    "How do I change a flat tire?",
    "What is the stock price of Apple?",
    "How do I train for a marathon in a month?",
    "Explain how blockchain works.",
    "What is the weather like in Delhi today?",
    "Who is the prime minister of Canada?",
    "How do I bake a chocolate cake?",
    "What are the rules of chess?",
    "How can I improve my credit score?",
    "Translate good morning into French.",
    "How do I install Windows on a Mac?",
    "What is the tallest mountain in the world?",
    "Write me a poem about the ocean.",
    "How do I start a podcast?",
]


def load_meta():
    path = os.path.join(INDEX_DIR, "meta.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_sets(auto: bool):
    EVAL_DIR.mkdir(exist_ok=True)
    meta = load_meta()

    # one entry per distinct question text, so duplicates don't get sampled twice
    seen, pool = set(), []
    for doc in meta:
        key = doc["question"].strip().lower()
        if key not in seen:
            seen.add(key)
            pool.append(doc)

    rng = random.Random(SEED)
    sample = rng.sample(pool, N_IN_SCOPE)

    paraphrases = {}
    if auto:
        key = os.getenv("GROQ_API_KEY")
        if not key:
            sys.exit("GROQ_API_KEY not set. Set it, or run without --auto and write paraphrases by hand.")
        from groq import Groq
        client = Groq(api_key=key)
        model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        for doc in sample:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": (
                        "Rewrite the medical question the way a worried layperson would type it into a "
                        "search box. Use different wording from the original, keep the same meaning, "
                        "do not add new medical details. Return only the rewritten question.")},
                    {"role": "user", "content": doc["question"]},
                ],
                temperature=0.7,
                max_completion_tokens=400,  # reasoning models spend tokens thinking, so leave room
                extra_body={"reasoning_effort": "low"},
            )
            text = (resp.choices[0].message.content or "").strip()
            if not text:
                sys.exit("Groq returned an empty paraphrase. Try again, or write paraphrases by hand.")
            paraphrases[doc["id"]] = text

    with open(IN_SCOPE_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "original_question", "paraphrase"])
        for doc in sample:
            w.writerow([doc["id"], doc["question"], paraphrases.get(doc["id"], "")])

    if not OUT_SCOPE_CSV.exists():
        with open(OUT_SCOPE_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["question"])
            for q in DEFAULT_OUT_OF_SCOPE:
                w.writerow([q])

    print(f"Wrote {IN_SCOPE_CSV} ({N_IN_SCOPE} rows) and {OUT_SCOPE_CSV}.")
    if auto:
        print("Read every paraphrase and fix any that are too close to the original or change the meaning.")
    else:
        print("Fill in the 'paraphrase' column by hand: reword each question in your own words.")


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def pct(x):
    return f"{100 * x:.0f}%"


def fmt_ci(k, n):
    lo, hi = wilson(k, n)
    return f"{pct(k / n)} ({pct(lo)}-{pct(hi)})"


_FOCUS_PATTERNS = [
    r"^what is \(are\) (.+?)\s*\?*$",
    r"^what are the symptoms of (.+?)\s*\?*$",
    r"^what causes (.+?)\s*\?*$",
    r"^is (.+?) inherited\s*\?*$",
    r"^how many people are affected by (.+?)\s*\?*$",
    r"^what are the treatments for (.+?)\s*\?*$",
    r"^how to diagnose (.+?)\s*\?*$",
    r"^what are the genetic changes related to (.+?)\s*\?*$",
    r"^who is at risk for (.+?)\s*\?*$",
    r"^what is the outlook for (.+?)\s*\?*$",
    r"^what to do for (.+?)\s*\?*$",
]


def norm(text):
    return " ".join("".join(c if c.isalnum() else " " for c in text.lower()).split())


def extract_focus(question):
    """Pull the disease/topic out of a MedQuAD-style question, or None if the template is unknown."""
    q = question.strip()
    for pat in _FOCUS_PATTERNS:
        m = re.match(pat, q, flags=re.IGNORECASE)
        if m:
            return norm(m.group(1))
    return None


def search_all(questions, index, embedder, top_k):
    q_emb = np.array(list(embedder.embed(questions)), dtype=np.float32)
    faiss.normalize_L2(q_emb)
    return index.search(q_emb, top_k)


def run_eval():
    if not IN_SCOPE_CSV.exists() or not OUT_SCOPE_CSV.exists():
        sys.exit("Run 'python eval_retrieval.py make' first.")

    meta = load_meta()
    index = faiss.read_index(os.path.join(INDEX_DIR, "faiss.index"))
    embedder = TextEmbedding(model_name=EMB_MODEL_NAME)
    id_to_pos = {str(doc["id"]): i for i, doc in enumerate(meta)}  # CSV ids are strings

    with open(IN_SCOPE_CSV, newline="", encoding="utf-8-sig") as f:
        in_rows = [r for r in csv.DictReader(f)]
    missing = [r["id"] for r in in_rows if not r["paraphrase"].strip()]
    if missing:
        sys.exit(f"{len(missing)} rows in {IN_SCOPE_CSV} have no paraphrase yet. Fill them in first.")

    with open(OUT_SCOPE_CSV, newline="", encoding="utf-8-sig") as f:
        out_qs = [r["question"].strip() for r in csv.DictReader(f) if r["question"].strip()]

    # ---------- in-scope: retrieval quality ----------
    D, I = search_all([r["paraphrase"] for r in in_rows], index, embedder, TOP_K)
    ranks, topic_ranks, top_scores, top1_questions = [], [], [], []
    n_topic = 0
    for row, scores, idxs in zip(in_rows, D, I):
        target = meta[id_to_pos[str(row["id"]).strip()]]
        focus = extract_focus(row["original_question"])
        rank, topic_rank = None, None
        top1_q = ""
        for pos, idx in enumerate(idxs):
            if idx == -1:
                continue
            doc = meta[idx]
            if pos == 0:
                top1_q = doc["question"]
            # strict hit: the same entry, or a duplicate entry with an identical answer
            if rank is None and (str(doc["id"]) == str(target["id"]) or doc["answer"].strip() == target["answer"].strip()):
                rank = pos + 1
            # right-condition hit: the retrieved question is about the same disease/topic
            if topic_rank is None and focus and focus in norm(doc["question"]):
                topic_rank = pos + 1
        if focus:
            n_topic += 1
        ranks.append(rank)
        topic_ranks.append(topic_rank)
        top_scores.append(float(scores[0]))
        top1_questions.append(top1_q)
    n_in = len(in_rows)

    # ---------- out-of-scope: top scores ----------
    D2, _ = search_all(out_qs, index, embedder, 1)
    out_scores = [float(s[0]) for s in D2]
    n_out = len(out_qs)

    lines = []
    lines.append(f"## Retrieval evaluation\n")
    lines.append(f"{n_in} in-scope questions (paraphrased from MedQuAD entries) and {n_out} out-of-scope questions. "
                 f"Intervals are 95% Wilson intervals.\n")

    lines.append("### Retrieval quality (in-scope)\n")
    lines.append("Strict = the exact MedQuAD entry (or an identical-answer duplicate) is retrieved. "
                 "Right condition = a retrieved question is about the same disease/topic, even if it is a different "
                 "question type (e.g. 'what is X' instead of 'how common is X').\n")
    lines.append("| Metric | Strict (same entry) | Right condition (same topic) |")
    lines.append("| --- | --- | --- |")
    for k in (1, 3, 5):
        hits = sum(1 for r in ranks if r is not None and r <= k)
        t_hits = sum(1 for r in topic_ranks if r is not None and r <= k)
        t_cell = fmt_ci(t_hits, n_topic) if n_topic else "n/a"
        lines.append(f"| hit@{k} | {fmt_ci(hits, n_in)} | {t_cell} |")
    lines.append(f"\nRight-condition metric computed on {n_topic} of {n_in} questions whose template could be parsed.\n")

    lines.append("### Confidence threshold sweep\n")
    lines.append("In-scope questions should be answered; out-of-scope questions should trigger the fallback.\n")
    lines.append("| Threshold | In-scope answered | In-scope wrongly refused | Out-of-scope correctly refused |")
    lines.append("| --- | --- | --- | --- |")
    for t in THRESHOLDS:
        answered = sum(1 for s in top_scores if s >= t)
        refused_ok = sum(1 for s in out_scores if s < t)
        mark = " (current)" if abs(t - CURRENT_THRESHOLD) < 1e-9 else ""
        lines.append(
            f"| {t:.2f}{mark} | {fmt_ci(answered, n_in)} | {fmt_ci(n_in - answered, n_in)} | {fmt_ci(refused_ok, n_out)} |"
        )
    lines.append("")

    # failures worth reading
    lines.append("### Misses to inspect\n")
    misses = [(r, s) for r, rank, s in zip(in_rows, ranks, top_scores) if rank is None]
    if not misses:
        lines.append("No in-scope question missed the top 5.\n")
    else:
        for r, sc, rq in [(r, sc, top1_questions[i]) for i, (r, sc) in enumerate(zip(in_rows, top_scores)) if ranks[i] is None][:15]:
            lines.append(f"- \"{r['paraphrase']}\" (wanted: \"{r['original_question']}\"; got: \"{rq}\"; top score {sc:.2f})")
        lines.append("")
    lines.append("### Out-of-scope questions that would NOT trigger the fallback at the current threshold\n")
    leaks = [(q, s) for q, s in zip(out_qs, out_scores) if s >= CURRENT_THRESHOLD]
    if not leaks:
        lines.append("None.\n")
    else:
        for q, s in leaks:
            lines.append(f"- \"{q}\" (top score {s:.2f})")
        lines.append("")

    text = "\n".join(lines)
    print(text)
    RESULTS_MD.write_text(text, encoding="utf-8")
    print(f"\nSaved to {RESULTS_MD}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["make", "run"])
    parser.add_argument("--auto", action="store_true", help="draft paraphrases with Groq (make mode)")
    args = parser.parse_args()
    if args.mode == "make":
        make_sets(args.auto)
    else:
        run_eval()


if __name__ == "__main__":
    main()
