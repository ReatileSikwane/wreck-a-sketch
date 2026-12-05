# Converse with Aristotle

A retrieval-augmented generation (RAG) chatbot that answers questions about Aristotle's *Nicomachean Ethics* using only passages retrieved from the text. Every answer cites the passages it relies on, the sources are shown next to the answer, and the system refuses when the text does not contain an answer instead of improvising. Everything runs locally on a CPU-only laptop with 8 GB of RAM, using open-source tools and no paid APIs.

> **Status: work in progress.** Ingestion, chunking, retrieval, generation, the Streamlit interface and an evaluation harness all work end to end. The evaluation numbers below are a first baseline on a 20-question set that is not yet frozen. Improvements (reranking, a glossary for Greek terms, the *Politics*) are planned and listed in the roadmap.

## Demo

<!-- TODO: add a GIF of one answered question with the Sources panel open, and one refusal. -->
`docs/demo.gif` (to be added)

## Why this project

A small local language model asked about Aristotle from memory sounds confident but gives no sources, drifts into modern self-help wording, and is not consistent from run to run. The baseline answers I recorded before adding retrieval are in `eval/baseline_no_rag.txt`. In one case the same model answered a question on one run and refused it on the next two, with identical settings.

This project grounds the model in the actual text, makes every claim traceable to a book and chapter, and measures how often that grounding holds, rather than judging it by eye.

## Architecture

```mermaid
flowchart TD
    A["Internet Classics Archive text file"] --> B["download.py"]
    B --> C["ingest.py: parse books and chapters, validate sequence"]
    C --> D["clean.py: reflow lines, fix dashes"]
    D --> E["chunk.py: sentence-packed chunks per chapter, with overlap"]
    E --> F["index.py: bge-small embeddings into ChromaDB"]
    Q["User question"] --> R["retrieve.py: top-k cosine search"]
    F --> R
    R --> G{"Top score above gate?"}
    G -- "no" --> X["Refuse without calling the model"]
    G -- "yes" --> P["prompt.py: persona, rules, numbered passages"]
    P --> L["generate.py: qwen2.5:3b via Ollama"]
    L --> V["pipeline.py: detect refusal token, validate citations"]
    V --> U["Streamlit UI: answer and sources"]
    X --> U
```

### Components

| Module | Function | Purpose |
|---|---|---|
| `src/download.py` | `download_all()` | Fetches the raw text and saves the original bytes untouched |
| `src/ingest.py` | `load_documents()` | Parses the file into sections labelled by work, book and chapter, and fails loudly if the structure is off (chapters must count 1, 2, 3 within each book, all 10 books must be present) |
| `src/clean.py` | `clean_text()` | Reflows hard-wrapped lines into paragraphs and converts the archive's typed dashes, with a word-level check that nothing is lost |
| `src/chunk.py` | `chunk_documents()` | Structure-aware chunking: never crosses a chapter boundary, packs whole sentences up to a word limit, carries overlap, and folds tiny remainders back into the previous chunk |
| `src/index.py` | `embed_and_index()` | Embeds chunks with `BAAI/bge-small-en-v1.5` and stores vectors, text and citation metadata in ChromaDB |
| `src/retrieve.py` | `retrieve(query, k, work)` | Top-k cosine similarity search, with an optional metadata filter by work |
| `src/prompt.py` | `build_prompt()` | Builds chat messages: Aristotle persona, strict grounding rules, numbered passages |
| `src/generate.py` | `generate()`, `generate_stream()` | Calls the local model through Ollama with a fixed seed and capped answer length |
| `src/pipeline.py` | `answer()` | Score gate, generation, refusal detection and citation validation |
| `app/streamlit_app.py` | | Chat interface that streams the answer and shows retrieved passages |
| `eval/evaluate.py` | `main()` | Retrieval-only and full-pipeline evaluation over a hand-written question set |

No orchestration framework (LangChain, LlamaIndex) is used. Each stage is short enough to write directly, and the aim was to understand the mechanics.

## Setup

Developed and run on Windows 11 with Python 3.14, 8 GB of RAM and no GPU. Commands below are PowerShell.

1. Install [Ollama](https://ollama.com) and pull the model:

   ```powershell
   ollama pull qwen2.5:3b
   ```

2. Create the environment and install dependencies:

   ```powershell
   git clone <your-repo-url>
   cd aristotle-rag
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   If PowerShell refuses to run the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

3. Build the index (about a minute on CPU after the model downloads):

   ```powershell
   python -m src.download
   python -m src.clean
   python -m src.chunk
   python -m src.index
   ```

4. Start the app:

   ```powershell
   python -m streamlit run app/streamlit_app.py
   ```

   Use `python -m streamlit`, not plain `streamlit`, so the project's modules can be imported.

The source text is not stored in this repository (see Data and licensing). Step 3 downloads it and builds everything locally.

## Sample interaction

**Q: What is justice?**

> Justice is a kind of mean, but not in the same way as the other virtues, related to an intermediate amount, while injustice relates to the extremes [1]. It is that in virtue of which the just man is said to be a doer, by choice, of that which is just ... [1].

Sources panel: `[1] Nicomachean Ethics V.5 | similarity 0.79 | cited`, followed by the passage, then the other retrieved passages tagged `retrieved`.

**Q: Do you know who won the 2018 World Cup?**

> I find nothing in the passages before me that answers this, and I will not guess.

The top similarity was 0.46, below the gate, so the language model was never called and the refusal was instant. The sources panel still shows what was retrieved, tagged "not sent to the model".

**A failure, kept on purpose. Q: How do we find happiness?** The answer said happiness is an activity "not dependent on external goods" and cited X.6 for a conclusion drawn from X.8. The X.8 passage actually says a man will also need external prosperity. The citation marker pointed at a real passage, but the claim did not match it. Citation markers show what the model copied, not that the claim is faithful, which is why the evaluation plan includes hand grading (see below).

## Design decisions

**Chunking.** Chapters range from about 165 to 2,300 words, too long to embed or to fit several into a 4,096-token context window. Chunks target 180 words with 40 words of overlap and are built from whole sentences, splitting at semicolons where needed because Aristotle's sentences run long. A chunk never crosses a chapter boundary, so every chunk has an exact citation such as `Nicomachean Ethics IV.2`. A coverage test confirms that every sentence of every chapter appears intact in some chunk.

**Embeddings and index.** `bge-small-en-v1.5` has a 512-token limit, safely above the largest chunk, and runs on CPU. Embeddings are computed explicitly and normalised, and the Chroma collection uses cosine distance, so similarity is simply `1 - distance`. Queries get the model's retrieval instruction prefix and documents do not. ChromaDB was chosen over FAISS because it stores text and metadata alongside the vectors and persists to disk, which suits a corpus of a few hundred chunks.

**Two-layer refusal.** A score gate refuses clearly unrelated questions before any model call. For questions that look related, the system prompt tells the model to reply with a fixed token when the passages do not answer, and code detects that token and replaces it with a persona-voiced message. A small model cannot be trusted to refuse on its own, and a score threshold cannot catch off-topic questions that share vocabulary with the text, so both layers are needed.

**Citations.** The model cites passage numbers like `[1]`, which a small model can copy reliably. Code translates them into real book and chapter citations from chunk metadata, flags numbers that do not exist, and flags answers with no citation.

**Model choice.** `qwen2.5:3b` was chosen over `llama3.2:3b` on three measurements: faster once loaded (13.7 s against 16.0 s for the same question), smaller in memory (2.2 GB against 2.6 GB), and more consistent across repeated runs. Generation uses a fixed seed, a low temperature and a capped answer length so runs are reproducible. The model name lives in `config.py`, so swapping in a hosted model later is a one-line change.

## Evaluation

The test set is `eval/questions.yaml`: 20 hand-written questions, 10 in-corpus, 6 out-of-corpus and 4 ambiguous (the text answers only part of the question). For each in-corpus question, the chapters that answer it were chosen by reading the text and recorded before running the retriever, so the test does not simply measure the system against itself. Some questions accept more than one chapter.

Two modes run from one script:

```powershell
python -m eval.evaluate              # retrieval only, no language model, about a minute
python -m eval.evaluate --generate   # full pipeline, roughly ten minutes
```

Every run is saved to `eval/results/` with the settings used (model, chunk size, gate, seed), so changes can be compared run against run.

### Baseline results (v0, 20 questions)

Retrieval, using the top 4 passages the model would see:

| Category | n | hit@1 | hit@4 | hit@8 |
|---|---|---|---|---|
| In-corpus | 10 | 3/10 | 7/10 | 9/10 |
| Ambiguous | 4 | 0/4 | 2/4 | 4/4 |

A hit means a retrieved chunk came from a chapter listed as an answer.

Full pipeline:

| Measure | Result |
|---|---|
| Out-of-corpus questions correctly refused | 6/6 (5 by the score gate, 1 by the model) |
| In-corpus questions wrongly refused | 1/10 |
| Answered with no citation | 0/9 |
| Answered with an invalid citation number | 0/9 |
| Cited at least one expected chapter | 6/9 |
| Time per answered question (CPU, 8 GB RAM) | roughly 25 to 45 seconds |

Similarity scores: in-corpus top scores ranged from 0.52 to 0.80 (median 0.69), out-of-corpus from 0.40 to 0.60 (median 0.44). The current gate is 0.50.

### What the numbers show

- **Ranking is the main retrieval weakness.** The right chapter is in the top 8 for 9 of 10 in-corpus questions but in the top 4 for only 7. The model only sees four passages, so a correct chapter at rank 5 to 8 might as well be missing. The one wrongly refused in-corpus question was this case: the answering chapter was ranked fifth, the model never saw it, and refusing was the honest response to the context it had.
- **Long chapters crowd results.** One question returned the same chapter four times, leaving no room for other chapters.
- **Vocabulary gap.** Ross translates the Greek *eudaimonia* as "happiness" and never prints the Greek, so "What is eudaimonia?" scores only about 0.52 and retrieves related but wrong passages.
- **Similarity scores are compressed.** Embedding scores for relevant and irrelevant text overlap in the middle range (about 0.55 to 0.65), so the gate catches unrelated questions like sports trivia but not topics that share the text's vocabulary.
- **Failure types are distinct.** Retrieval miss; false refusal caused by a miss; answer grounded in the wrong chapter; and an unfaithful claim inside the right chapter. The first three are measured automatically. The last needs hand grading.

### Caveats

The set is small, so one question moves a percentage by 10 points; counts are reported alongside percentages. Most out-of-corpus questions so far are easy, so the 6/6 refusal figure says little about hard cases such as questions about other philosophers' ideas that reuse words like "duty" and "virtue". The set also deliberately includes known-hard cases, so the hit rate should not be read as typical user accuracy. All numbers are tuning-set numbers.

## Known limitations

- Answers are stitched from near-verbatim passages and can read as archaic to a modern reader. Paraphrase would help readability but is where a 3B model drifts from the text.
- There is no conversation memory. Each question is answered independently, so a follow-up like "and what about courage?" fails.
- Citation markers prove the model copied a number, not that the claim matches the passage. Some claims are attributed to the wrong passage or merge reasoning from two chapters.
- Verse quotations are reflowed into short paragraphs, and some chunks begin mid-sentence because splitting happens at semicolons.
- The corpus is one book in one translation. "Out of corpus" means outside this translation of this work, not outside Aristotle's thought (the real Aristotle wrote on poetry, for example).
- A 3B model on CPU is slow, and answer quality is variable.

## Roadmap

- [x] Ingestion and cleaning with structural validation
- [x] Structure-aware chunking with coverage test
- [x] Embedding, indexing and retrieval with citation metadata
- [x] Generation with two-layer refusal and citation validation
- [x] Streamlit interface with streamed answers and source passages
- [x] Evaluation harness (retrieval-only and full pipeline), 20 questions
- [ ] Freeze the question set at about 26 questions, adding phrasing pairs (neutral, second person, "Aristotle says") and harder out-of-corpus cases
- [ ] Hand-graded faithfulness sample over generated answers
- [ ] Retrieval experiments, one at a time against the frozen set: cap chunks per chapter, raise k, glossary for Greek terms, cross-encoder reranker
- [ ] Prompt experiments: persona strength, plain-language explanation step
- [ ] Add Aristotle's *Politics* (needs its own parser)
- [ ] Conversation memory through query rewriting
- [ ] Demo GIF and final results table

## Data and licensing

The text is the English translation of the *Nicomachean Ethics* by W. D. Ross as published by [The Internet Classics Archive](http://classics.mit.edu/Aristotle/nicomachaen.html) (MIT). The archive's own statement reserves rights over its web presentation, so this repository does not include the text or anything derived from it. `data/` is git-ignored, and `src/download.py` fetches the file for you. Check the translation's public-domain status for your own country before redistributing it.

Evaluation result files contain the model's answers and chapter references, not the retrieved passage text.

## Repository structure

```
aristotle-rag/
  README.md
  requirements.txt
  config.py            # model names, paths, chunking and gate settings
  src/                 # pipeline modules (see Components)
  app/streamlit_app.py
  eval/
    questions.yaml     # hand-written test set
    evaluate.py
    baseline_no_rag.txt
    results/           # one JSON file per evaluation run
  scratch/             # diagnostic scripts used while building each stage
  data/                # git-ignored: raw text, processed JSON, Chroma index
```
