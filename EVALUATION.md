# ChatPDF evaluation

Run these commands from the folder containing `evaluate.py` and `ChatPDF_Live_Results.csv`. Python 3.10 or newer is required. Python 3.12 was used for testing.

## Check the published arithmetic

```sh
python evaluate.py
```

This command uses only the Python standard library. It counts the existing human verdicts and checks for missing or duplicate cases, invalid labels and inconsistent passage ranks. It makes no requests. The CSV contains summaries of the December 19, 2026 Playground answers. Reading those verdicts verifies the arithmetic. You can independently check each grade against [the paper](https://github.com/AbirChakrabortty/ChatPdf/blob/main/TransformerAttenctionMechanism.pdf) or perform a new run.

| Measure | With retrieval | Without retrieval |
| --- | ---: | ---: |
| Correct factual answers | 19/20 | 15/20 |
| Factual contradictions | 0/20 | 2/20 |
| Missed factual answers | 1/20 | 3/20 |
| Correct refusals on missing information | 5/5 | 5/5 |
| Overall correct decisions | 24/25 | 20/25 |

The 20 percentage point difference in factual accuracy applies to this paper and these questions. Neither setup invented an answer to the five out-of-scope questions. Relative reduction on those five is undefined because the baseline error count is zero.

## Repeat retrieval locally

Place the script and CSV in the [ChatPdf repository](https://github.com/AbirChakrabortty/ChatPdf) beside `requirement.txt` and `TransformerAttenctionMechanism.pdf`. Use a virtual environment.

```sh
python -m pip install -r requirement.txt
python evaluate.py --retrieve run1
```

The script verifies the PDF checksum. Its first run may download the MiniLM model. Pass `--encoder PATH` to use a local copy of all-MiniLM-L6-v2. The search uses a fresh Chroma collection, 1,000-character chunks with up to 200 characters of overlap and four passages per query. Open `run1/run.json` to inspect each actual passage and page. Matching a page alone does not establish that the passage contains the answer. Timings cover query embedding and similarity search only. They vary by machine.

## Optional live comparison

Only use this step after checking your Groq account is on the free plan and has sufficient quota. The script cannot verify billing status. Set `GROQ_API_KEY` in your environment or an untracked local `.env` beside the script. Keep that file private.

```sh
python evaluate.py --live run1
python evaluate.py --review run1
python evaluate.py --csv run1/reviewed.csv
```

The first command sends the questions and retrieved excerpts to Groq. A full run uses 50 generation requests. It spaces requests by at least 10 seconds and stops on an API error. Run the same command to resume saved work. The Python client uses the Groq SDK installed with langchain-groq. The original comparison used Groq Playground. Model availability, service defaults and model outputs can change.

Both conditions use qwen/qwen3.8-27b at temperature zero with separate conversations. One uses the project's recorded system prompt and retrieved passages. The other names the paper and requests an answer from memory or a refusal. The instructions differ between conditions. No reference answers or old grades are sent to the model.

During review, check the full paper and each response. Record the first supporting passage rank or zero if none of the four contains the answer. Judge the two answers separately.

- **Correct** requires all requested facts, including units where relevant.
- **Incorrect** covers contradictions or unsupported answers, including a false claim followed by a refusal.
- **Missed answer** covers a refusal or incomplete response to a factual question without a false claim.
- **Correct abstention** means the question was outside the paper and the model declined without inventing details.

For example, question 16 asks for the base model's training duration. Page 7 gives 100,000 steps and 12 hours. The 300,000-step figure belongs to the big model. On question 23 the original search missed the passage giving 2,048. The resulting refusal counts as a missed answer.

The reviewer can resume with the same directory. Use a fresh directory for another experiment. Keep run files local until you have reviewed their contents. These results evaluate one paper and do not measure Streamlit latency or general hallucination rates.
