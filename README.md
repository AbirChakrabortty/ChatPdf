# ChatPDF

I built ChatPDF to ask questions about a PDF and check the answer against the original text. Upload a document in the Streamlit sidebar, ask a question, then open **View Source Chunks** under the answer to see which passages the app used.

## Try it with a research paper

I included [*Attention Is All You Need*](TransformerAttenctionMechanism.pdf) by Vaswani et al. as a sample PDF. Try asking this question.

> How many attention heads did the authors use, and what was the dimension of each head?

The paper gives **8 heads**, with **64 dimensions** each for the keys and values. You can check this on the fifth page of the PDF, in Section 3.2.2. The app counts pages from zero, so look for **Page 4** in the source previews.

For a question that takes a little more explanation, try asking why the authors added positional encodings to the input embeddings.

## Run it locally

Use Python 3.12 and a [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/AbirChakrabortty/ChatPdf.git
cd ChatPdf
```

Create a virtual environment and install the dependencies.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS or Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Copy [.env.example](.env.example) to `.env` in the same folder as [app.py](app.py). Fill in your own key locally. You can optionally set `GROQ_MODEL` if the default model is unavailable.

```dotenv
GROQ_API_KEY=your_groq_api_key_here
```

Keep this file private. It's already listed in [.gitignore](.gitignore).

Start the app from the same terminal.

```bash
python -m streamlit run app.py
```

Open the **Local URL** printed in the terminal, usually `http://localhost:8501`. The first run downloads the embedding model. You'll also need an internet connection for Groq to answer questions.

## Privacy and safe use

PDF embeddings are created locally. Questions and retrieved passages are sent to Groq, so do not upload sensitive or confidential documents. Each upload gets its own in-memory Chroma collection. Removing or replacing a file or pressing Clear document attempts to delete that collection and clears the chat. Disconnecting a browser does not guarantee immediate cleanup; restart the server to clear its in-memory data. This is a local educational application, not a hardened multi-tenant service.

## How it works

I used retrieval-augmented generation (RAG) to find the parts of the PDF that are relevant to each question.

1. **Read and split the PDF.** LangChain's `PyPDFLoader` extracts text page by page. The splitter creates chunks of up to 1,000 characters with up to 200 characters of overlap so a sentence near a boundary can appear in both chunks.
2. **Index the text.** The `all-MiniLM-L6-v2` model runs locally and converts each chunk into a numerical vector. Chroma stores the vectors along with the text and page details.
3. **Find relevant passages.** The same model converts the question into a vector. Chroma searches for up to four chunks with similar meaning.
4. **Generate an answer.** The app sends the question and retrieved passages to `qwen/qwen3.8-27b` through Groq. The prompt asks the model to say when the passages don't contain an answer.

For the sample paper, the splitter produced 52 chunks from 15 pages. The source previews make it easier to tell whether the search found the right part of the paper before judging the answer.

## Evaluation results

The benchmark uses the sample research paper with 20 factual questions and 5 questions whose answers are absent from the PDF. Qwen was tested in Groq Playground at temperature 0, with ChatPDF's retrieved context and prompt, and separately with a prompt asking it to answer from memory. The answers were checked against the paper.

| Metric | Without RAG | With RAG |
| --- | ---: | ---: |
| Factual answer accuracy | 75% (15/20) | 95% (19/20) |
| Overall accuracy (including correct refusals) | 80% (20/25) | 96% (24/25) |
| Factual contradiction rate | 10% (2/20) | 0% (0/20) |

The top four retrieved chunks contained supporting evidence for 19 of the 20 factual questions. Average local retrieval time was 14.67 ms in the original run (excluding answer generation). Both setups correctly refused all five questions outside the paper.

These results apply to this single-paper benchmark and the original frozen evaluation prompt. The app prompt has since been updated to treat retrieved text as untrusted; these results are not a new evaluation of that revision. They do not establish general accuracy or a general hallucination rate.

Run the following command to check the published scores from the reviewed answers. No API key is needed for this step.

```bash
python evaluate.py
```

- [Evaluation guide and testing method](EVALUATION.md)
- [Questions, answers and reviewed results](ChatPDF_Live_Results.csv)
- [Evaluation script](evaluate.py)

## Current limitations

- **Use non-sensitive PDFs only.** The app is intended for local use. Each new upload is isolated; a disconnected session may leave its index in memory until the server exits.
- **Input limits.** Files are limited to 25 MB, 300 pages and two million extracted text characters. These checks do not guarantee protection against every malformed or resource-intensive PDF.
- **Model reliability.** Retrieval and prompt instructions can reduce unsupported answers but cannot guarantee accuracy or prevent all prompt injection. Verify claims against the displayed source chunks.
- **Ask complete questions.** The chat shows previous messages, but only the current question and retrieved text go to the model.
- **Use PDFs with selectable text.** The app doesn't perform OCR on scanned pages.

## Project files

[app.py](app.py) runs the complete app. The numbered scripts show how I built up the pipeline. You can run the app without running them first.

| Script | What it does |
| --- | --- |
| [01](module_01_connection.py) | Sends a question to Groq |
| [02](module_02_connection.py) | Combines a prompt template, a chat model and an output parser |
| [03](module_03_connection.py) | Loads the sample PDF and splits it into chunks |
| [04](module_04_connection.py) | Creates embeddings and searches a local Chroma collection |
| [05](module_05_rag_chain.py) | Runs the retrieval chain with two sample questions |

Scripts 04 and 05 save their index in `chroma_db/`. The Streamlit app uses an in-memory collection.

## Tests and development

Run the offline regression tests from the repository root; no model download or API key is needed.

```bash
python -m unittest discover -s tests -v
python evaluate.py
```

With dependencies installed, the suite also exercises real Chroma collections with deterministic local test embeddings. GitHub Actions runs offline and Chroma integration checks. See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and [ROADMAP.md](ROADMAP.md).

## License and availability

This repository is publicly viewable, but no code license has been selected yet. Public visibility is not a grant of open-source reuse rights. Contact the maintainer for permission before redistributing code. The included research paper is third-party material and its rights are separate from the project code.

No hosted public demo is currently documented. Use the local installation steps above.
