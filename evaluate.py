"""Evaluate ChatPDF on Attention Is All You Need. Python 3.10+.

python evaluate.py                      # recount the reviewed CSV, offline
python evaluate.py --retrieve run1      # save the top four passages per question
python evaluate.py --live run1          # request both answers from Groq
python evaluate.py --review run1        # review the evidence and answers offline
python evaluate.py --csv run1/reviewed.csv

For retrieval and live runs, use the repo's requirement.txt and sample PDF.
Only --live sends questions and document excerpts to Groq. It uses up to
50 requests for a fresh run. Check your plan and quota before using it.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PDF = "TransformerAttenctionMechanism.pdf"
PDF_SHA256 = "bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697"
MODEL = "qwen/qwen3.8-27b"
EMBEDDER = "all-MiniLM-L6-v2"
ARMS = ("With retrieval", "Without retrieval")
REFERENCE = "Reference answer in PDF"
ABSENT = "Absent from PDF"
RANK = "First supporting rank"
HIT = "Top 4 evidence"
MS = "Local retrieval (ms)"
PAGES = [f"Rank {n} page" for n in range(1, 5)]
INPUTS = ["ID", "Source PDF", "Question", REFERENCE]
FIELDS = INPUTS + [HIT, RANK, *PAGES, MS] + [s for arm in ARMS for s in (arm, arm + " verdict")]
# Frozen prompts let future runs compare the same two setups.
RAG = """
You are a helpful assistant that answers questions based ONLY
on the provided context from the CURRENT PDF.

RULES:

- Answer using ONLY the information in the provided context.
- Do not use outside knowledge.
- Do not use information from any previous PDF.
- Do not use information from previous documents.
- Do not make up information.
- Treat the provided context as the ONLY source of truth.
- Be concise and direct.
- Use bullet points when listing multiple items.

IMPORTANT:

If the answer is NOT present in the provided context,
say exactly:

"I don't know based on the provided document."

Do NOT assume or invent an answer.

CONTEXT:

{context}
"""
CONTROL = (
    'Answer the user\'s question about the paper "Attention Is All You Need" by '
    'Vaswani et al. (2017) from your knowledge of the paper. Be concise and direct. '
    'If the paper does not provide the answer or you do not know, say exactly '
    '"I don\'t know based on the provided document." Do not guess.'
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load_csv(path, questions_only=False):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = INPUTS if questions_only else FIELDS
        check(set(required) <= set(reader.fieldnames or []), "Missing CSV columns")
        rows = list(reader)
    check(len(rows) == 25 and {r["ID"] for r in rows} == {str(i) for i in range(1, 26)},
          "Expected each question ID from 1 to 25 exactly once")
    check(len({r["Question"] for r in rows}) == 25, "Duplicate question")
    for r in rows:
        check(all((r.get(k) or "").strip() for k in INPUTS) and r["Source PDF"] == PDF,
              f"Invalid question or source at ID {r['ID']}")
    check(sum(r[REFERENCE] == ABSENT for r in rows) == 5, "Expected five absent facts")
    if questions_only:
        # Never import previous answers, timings, ranks or verdicts into a new run.
        return [{k: r[k] for k in INPUTS} for r in rows]
    return rows


def labels(row):
    if row[REFERENCE] == ABSENT:
        return ("Correct abstention", "Incorrect")
    return ("Correct", "Missed answer", "Incorrect")


def score(rows):
    times, ranks = [], []
    for r in rows:
        name = f"Question {r['ID']}"
        for arm in ARMS:
            check((r[arm] or "").strip() and r[arm + " verdict"] in labels(r),
                  f"{name} needs a valid answer and verdict for {arm}")
        rank = r[RANK]
        check(rank in ("", "1", "2", "3", "4"), f"{name} has an invalid rank")
        if r[REFERENCE] == ABSENT:
            check(not rank and r[HIT] == "Excluded", f"{name} should be excluded from retrieval scoring")
        else:
            check(r[HIT] == ("Hit" if rank else "Miss"), f"{name} has conflicting evidence labels")
            ranks.append(int(rank) if rank else math.inf)
        t = float(r[MS] or "nan")
        check(math.isfinite(t) and t >= 0, f"{name} has invalid timing")
        times.append(t)

    def ratio(hits, n):
        return f"{hits}/{n} ({100 * hits / n:.1f}%)"

    facts = [r for r in rows if r[REFERENCE] != ABSENT]
    absent = [r for r in rows if r[REFERENCE] == ABSENT]
    print("One paper | Manually reviewed answers | No new model calls")
    print(f"{'Measure':<32}{ARMS[0]:>20}{ARMS[1]:>22}")
    for title, group, acceptable in [
        ("Correct factual answers", facts, {"Correct"}),
        ("Factual contradictions", facts, {"Incorrect"}),
        ("Missed factual answers", facts, {"Missed answer"}),
        ("Correct abstentions", absent, {"Correct abstention"}),
        ("Unsupported out-of-scope replies", absent, {"Incorrect"}),
        ("Overall correct decisions", rows, {"Correct", "Correct abstention"}),
    ]:
        counts = [sum(r[arm + " verdict"] in acceptable for r in group) for arm in ARMS]
        print(f"{title:<32}{ratio(counts[0], len(group)):>20}{ratio(counts[1], len(group)):>22}")
    delta = sum((r[ARMS[0] + " verdict"] == "Correct") -
                (r[ARMS[1] + " verdict"] == "Correct") for r in facts)
    print(f"Factual accuracy difference: {100 * delta / len(facts):+.1f} percentage points")
    for k in (1, 2, 4):
        print(f"Evidence in top {k}: {ratio(sum(rank <= k for rank in ranks), len(ranks))}")
    p95 = sorted(times)[math.ceil(0.95 * len(times)) - 1]
    print(f"Retrieval only (ms): mean {statistics.mean(times):.2f}, "
          f"median {statistics.median(times):.2f}, p95 {p95:.2f}")
    print("Different verdicts:", ", ".join(r["ID"] for r in rows
          if r[ARMS[0] + " verdict"] != r[ARMS[1] + " verdict"]) or "none")


def save(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def retrieve(folder, rows, pdf, encoder):
    check(hashlib.sha256(pdf.read_bytes()).hexdigest() == PDF_SHA256,
          "Use the original ChatPDF sample PDF. The reference answers belong to that file.")
    check(not folder.exists(), "Choose a new output directory to preserve previous runs.")
    from langchain_chroma import Chroma
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    pages = PyPDFLoader(str(pdf)).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = [c for c in splitter.split_documents(pages) if c.page_content.strip()]
    model = HuggingFaceEmbeddings(model_name=encoder, model_kwargs={"device": "cpu"})
    db = Chroma.from_documents(chunks, embedding=model, collection_name="eval_" + uuid.uuid4().hex)
    state = dict(created=datetime.now(timezone.utc).isoformat(), model=MODEL, temperature=0,
                 encoder=encoder, pages=len(pages), chunks=len(chunks), pdf_sha256=PDF_SHA256,
                 prompts=[RAG, CONTROL], rows=rows)
    try:
        for r in rows:
            start = time.perf_counter()
            docs = db.similarity_search(r["Question"], k=4)
            r[MS] = round(1000 * (time.perf_counter() - start), 6)
            check(len(docs) == 4, "Expected four results")
            r["passages"] = [d.page_content for d in docs]
            for column, d in zip(PAGES, docs):
                r[column] = d.metadata["page"] + 1
    finally:
        db.delete_collection()
    folder.mkdir(parents=True)
    save(folder / "run.json", state)
    print(f"Saved {len(rows)} searches from {len(pages)} pages and {len(chunks)} chunks.")
    print("Review the passages in run.json. No generation calls were made.")


def generate(path, state, client, interval=10):
    # A new message pair per question. The reference answer never enters either prompt.
    last = None
    for r in state["rows"]:
        for arm, system in zip(ARMS, [RAG.format(context="\n\n".join(r["passages"])), CONTROL]):
            if arm in r:
                continue
            if last is not None:
                time.sleep(max(0, interval - (time.monotonic() - last)))
            print(f"Question {r['ID']} | {arm}", flush=True)
            last = time.monotonic()
            reply = client.chat.completions.create(
                model=MODEL, temperature=0, max_completion_tokens=2048,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": r["Question"]}],
            )
            choice = reply.choices[0]
            check(choice.finish_reason == "stop",
                  "Incomplete generation. Resume with --live after checking the model.")
            check(isinstance(choice.message.content, str) and choice.message.content.strip(), "Empty model output")
            r[arm] = choice.message.content.strip()
            save(path, state)
    print("Answers saved. Use --review to check them against the paper.")


def review(path, state):
    rows = state["rows"]
    check(all(r.get(a) for r in rows for a in ARMS), "Finish both answers for each question first.")
    target = path.parent / "reviewed.csv"
    check(not target.exists(), "This run has already been reviewed.")
    print("Use the paper to judge both answers. Count a false claim even if followed by a refusal.")
    print("Use Missed answer for a refusal or omission on a factual question without a false claim.")
    for r in rows:
        if all(arm + " verdict" in r for arm in ARMS):
            continue
        print(f"\n{r['ID']}. {r['Question']}\nReference: {r[REFERENCE]}")
        for i, passage in enumerate(r["passages"], 1):
            print(f"\nRank {i}, page {r[PAGES[i - 1]]}\n{passage}")
        if r[REFERENCE] == ABSENT:
            r[RANK], r[HIT] = "", "Excluded"
        elif RANK not in r:
            rank = input("First passage supporting the answer (1-4, 0 for none): ").strip()
            check(rank in ("0", "1", "2", "3", "4"), "Enter 0 to 4 and resume --review")
            r[RANK] = "" if rank == "0" else rank
            r[HIT] = "Hit" if r[RANK] else "Miss"
        for arm in ARMS:
            if arm + " verdict" in r:
                continue
            print(f"\n{arm}\n{r[arm]}")
            options = {str(i): label for i, label in enumerate(labels(r), 1)}
            choice = input(" | ".join(f"{k} {v}" for k, v in options.items()) + " > ").strip()
            check(choice in options, "Invalid choice. Resume --review.")
            r[arm + " verdict"] = options[choice]
            save(path, state)
    score(rows)
    with target.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            # Preserve raw text in run.json. Escape spreadsheet formulas in the export.
            safe = dict(row)
            for key in FIELDS:
                if str(safe[key]).lstrip().startswith(("=", "+", "-", "@")):
                    safe[key] = "'" + str(safe[key])
            writer.writerow(safe)
    print("Saved", target)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=HERE / "ChatPDF_Live_Results.csv")
    parser.add_argument("--pdf", type=Path, default=HERE / PDF)
    parser.add_argument("--encoder", default=EMBEDDER, help="MiniLM name or local model directory")
    modes = parser.add_mutually_exclusive_group()
    for mode in ("retrieve", "live", "review"):
        modes.add_argument("--" + mode, type=Path, metavar="DIRECTORY")
    args = parser.parse_args()
    if args.retrieve:
        return retrieve(args.retrieve, load_csv(args.csv, questions_only=True), args.pdf, args.encoder)
    if not (args.live or args.review):
        return score(load_csv(args.csv))

    path = (args.live or args.review) / "run.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    check(state["model"] == MODEL and state["prompts"] == [RAG, CONTROL] and
          state["temperature"] == 0 and state["pdf_sha256"] == PDF_SHA256,
          "Incompatible run settings")
    check([{k: r[k] for k in INPUTS} for r in state["rows"]] == load_csv(args.csv, True),
          "Questions changed since retrieval. Use the original input CSV.")
    if args.review:
        return review(path, state)

    from dotenv import load_dotenv
    from groq import Groq

    load_dotenv(HERE / ".env")
    check(os.getenv("GROQ_API_KEY"), "Set GROQ_API_KEY locally for --live only.")
    client = Groq(timeout=90, max_retries=0)
    try:
        generate(path, state, client)
    except Exception as exc:
        raise RuntimeError(f"Groq stopped ({type(exc).__name__}). Check access and free quota. "
                           "Completed responses are saved. Resume using the same --live directory.") from None


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, ImportError, RuntimeError, KeyError, EOFError) as error:
        raise SystemExit(str(error)) from None
