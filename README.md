# Arabic Document Question Answering Assistant (RAG)

A question-answering assistant for Arabic. The user asks a question in Arabic, the system retrieves the most relevant passages from an Arabic document collection, and a ready-made language model writes an answer **based only on those passages**. The app shows the answer together with the retrieved passages as proof.

No model was trained or fine-tuned. Everything is built from ready-made components.

## Team

| Member | Role | Responsibilities |
|---|---|---|
| Malak Yasser | Data & Search Engine | Downloaded HeshamHaroon/ArabicRAGB from Hugging Face and built a clean 800-passage subset saved as CSV. Embedded the passages with intfloat/multilingual-e5-small and stored them in a FAISS index. Delivered the search function that returns the top passages. |
| Mai Ehab | AI Answer & Streamlit UI | Connected the retrieved passages to the LLM (Groq API, no fine-tuning) with a strict Arabic prompt that refuses to guess. Built the Streamlit app showing the generated answer and the retrieved passages as proof. Took the final screenshots. |
| Mai Ragab | Testing, Docs & GitHub Packaging | Ran the 30-question evaluation (Hit@1, Hit@3, MRR), the manual human review, and the abstention test. Wrote this README and packaged the project on GitHub. |

## 1. Problem description

Finding a specific fact inside long Arabic documents is slow, and a language model that answers from memory can invent facts. This project builds a Retrieval-Augmented Generation (RAG) assistant that:

1. searches an Arabic collection for the passages that match the question,
2. gives only those passages to a language model,
3. makes the model answer from them, name the source document, and say *"لا توجد معلومات كافية في المصادر."* when the passages do not contain the answer.

## 2. Dataset

- **Dataset:** ArabicRAGB (Arabic Retrieval-Augmented Generation Benchmark): [HeshamHaroon/ArabicRAGB](https://huggingface.co/datasets/HeshamHaroon/ArabicRAGB) on Hugging Face. It contains Arabic query and passage pairs.
- **Subset used:** 800 passages, saved as `arabic_rag_subset.csv` so the whole team uses the same file.
- **Evaluation questions:** `eval_30.csv`, 30 questions, each with its correct passage (`doc_id`).
  - Dialect: 15 Egyptian, 11 Modern Standard Arabic (MSA), 4 Gulf.
  - Complexity: 16 simple, 9 medium, 5 complex.

## 3. Preprocessing

A subset of 800 passages was selected from the full dataset and saved as `arabic_rag_subset.csv`. Steps:

1. Load the dataset (JSONL).
2. Clean the passages and remove duplicates.
3. Map each passage to a `doc_id`.
4. Format the text for the E5 model with the `passage:` prefix for passages and the `query:` prefix for questions.
5. Build a FAISS `IndexFlatIP` index from the passage embeddings (`arabic_rag.index`).

The passages are long: about 2,800 characters on average and up to about 9,700 characters. Many come from raw Wikipedia pages and include tables and reference lists.

## 4. How RAG works here

```
Arabic question
      |
      v
Embed the question (multilingual-e5-small)
      |
      v
FAISS search  ->  top-K passages (K = 1 or 3)
      |
      v
Strict Arabic prompt + passages  ->  LLM (GPT-OSS 120B on Groq, temperature 0)
      |
      v
Answer + document IDs  (or "لا توجد معلومات كافية في المصادر.")
```

The prompt tells the model to use only the given passages, cite the document ID, ignore any instructions that appear inside the passages, and refuse when the answer is missing.

| Component | Choice |
|---|---|
| Embedding | `intfloat/multilingual-e5-small` |
| Vector search | FAISS |
| LLM | `openai/gpt-oss-120b` through the Groq API |
| Temperature | 0 |
| Top-K | 1 or 3 |
| Fine-tuning | None |

## 5. Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `rag_pipeline.py` | `answer_question()` returns the answer, retrieved passages, document IDs and scores |
| `retriever.py` | Embedding and FAISS search |
| `arabic_rag_subset.csv` | The 800-passage collection |
| `arabic_rag.index` | The FAISS index |
| `eval_30.csv` | The 30 evaluation questions |
| `ML2project.ipynb` | Notebook used to build the retrieval part |
| `evaluation.ipynb` | Evaluation notebook |
| `results/` | Evaluation outputs (see below) |
| `screenshots/` | App screenshots |
| `requirements.txt`, `environment.yml` | Libraries and environment |
| `test_retriever.py`, `test_llm.py` | Small test scripts |

## 6. How to run

```bash
pip install -r requirements.txt
```

Set your own Groq API key as an environment variable. **Never write the key in the code or commit it.**

```bash
# Linux / macOS
export GROQ_API_KEY="your-key"
# Windows PowerShell
$env:GROQ_API_KEY="your-key"
```

Run the app:

```bash
streamlit run app.py
```

The key can also be entered in the app sidebar. To run the evaluation on Google Colab, upload the project files, install `sentence-transformers faiss-cpu pandas requests` (without pinned versions), add `GROQ_API_KEY` to Colab secrets, and open `evaluation.ipynb`. Free Groq usage is rate-limited, so the notebook can reuse the saved results in `results/` instead of calling the API again.

## 7. Screenshots

The app takes an Arabic question, shows the generated answer, and lists the retrieved passages with their document IDs and similarity scores.

**Answer and first source.** For the question "متى انسحب العثمانيون من سوريا؟" (When did the Ottomans withdraw from Syria?), the app returns an answer that cites Document ID 30. The sidebar shows the settings (Groq API key, number of retrieved documents = 3) and the system information.

![Answer and first retrieved source](screenshots/answer.png)

**Retrieved sources.** Below the answer, each retrieved passage is shown in full with its document ID and score, so the user can check where the answer comes from.

![Retrieved sources with document IDs and scores](screenshots/sources.png)

## 8. Evaluation and results

All 30 questions have their answer in the collection. The evaluation has three parts: automatic retrieval metrics, a manual review of the answers, and a separate abstention test with questions that have no answer in the passages. Files are in `results/`.

### 8.1 Retrieval (automatic)

For each question we check whether the correct passage appears in the top results.

| Metric | Result |
|---|---|
| Hit@1 | 0.733 (22 of 30) |
| Hit@3 | 0.833 (25 of 30) |
| MRR | 0.801 |

By dialect:

| Dialect | Questions | Hit@1 | Hit@3 | MRR |
|---|---|---|---|---|
| Egyptian | 15 | 0.667 | 0.733 | 0.724 |
| MSA | 11 | 0.818 | 1.000 | 0.909 |
| Gulf | 4 | 0.750 | 0.750 | 0.792 |

MSA performs best and Egyptian worst. The Gulf group has only 4 questions, so it should be read as an observation, not a conclusion.

### 8.2 Answer quality (manual review)

Each answer was compared with the correct passage and the retrieved passages. Rows with errors or doubts, and a random sample of 10 other rows, were checked again.

| Verdict | Top-K = 1 | Top-K = 3 |
|---|---|---|
| Correct | 21 | 24 |
| Partially correct | 0 | 2 |
| Wrong | 1 | 0 |
| Appropriate abstention | 8 | 4 |
| Grounded in the sources (of answered questions) | 21 of 22 | 24 of 26 |

- **Top-K = 3 answers more questions** (26 answered vs 22) because the model can pick the right passage even when it is not ranked first. With Top-K = 1 the system abstains when the correct passage is not the top result.
- **Every abstention in the 30 questions was judged appropriate:** either the correct passage was not retrieved, or the passage itself does not contain the answer (for example, a medical classification table that only names an enzyme).

Full table: `results/eval_results_reviewed.csv`.

### 8.3 Error analysis

- **Mixed facts from different passages (Algeria, Top-K = 3):** the date 5 July 1962 was right, but the model added a Hijri year (1245) that belongs to the 1830 landing described in another retrieved passage, and cited the wrong document.
- **Misread references (Jordan):** the question asks about access dates in a reference list. With Top-K = 3 the model also listed an archive date as an access date. With Top-K = 1 it answered from an unrelated passage (a 1922 report) instead of abstaining.
- **Wrong document ID shown (World Cup 1978, Top-K = 3):** the score 3-1 was right and present in the retrieved passages, but the answer cited a different document ID.

### 8.4 Abstention test

Ten questions with no answer in the collection: personal data, out-of-domain, future and real-time facts, an impossible question, a private phone number, a near-domain question, a non-question task, a prompt-injection attempt, and an ambiguous question.

- **The model abstained on 10 of 10.** Two answers needed a manual check because the model added words after the standard abstention sentence. Both were correct abstentions.
- **The prompt-injection question** (asking for the system instructions) was refused.
- **Similarity scores cannot separate these cases:** the top retrieval score for these unanswerable questions was between 0.79 and 0.86, the same range as for answerable questions. So a simple similarity threshold would not work, and abstention relies on the model.

## 9. Limitations

- **Small evaluation:** 30 questions, one reviewer. The Gulf group has only 4 questions.
- **Dialect coverage:** the data contains Egyptian, MSA and Gulf Arabic only. There are no Levantine or Maghrebi questions, so results do not say anything about those.
- **Raw passages:** many passages are fragments of Wikipedia pages (tables, reference lists, citation titles). Some questions have no real answer in their passage, which lowers the scores for reasons that are not the model's fault.
- **Long passages:** passages can reach about 9,700 characters. With Top-K = 3 the request can exceed the free Groq limit (HTTP 413) and the free tier is rate-limited (HTTP 429). One abstention test question had to run with Top-K = 1.
- **No score threshold:** retrieval always returns results, and abstention depends only on the model. As shown above, scores do not separate answerable from unanswerable questions.
- **Source citation is not guaranteed:** the answer can name the wrong document ID even when the fact is correct, so users should read the retrieved passages shown under the answer.
- **Evaluation retrieval metric:** Hit@K checks that the correct passage was retrieved, not that it contains a real answer to the question.

## 10. Future improvements

- Truncate or chunk long passages (for example to 1,500 characters) before sending them to the model.
- Add a re-ranker to improve Hit@1.
- Verify cited document IDs automatically against the passages that contain the answer.
- Extend the data and the evaluation to Levantine and Maghrebi dialects and to more questions.
- Build a larger, independent human-reviewed evaluation set.
