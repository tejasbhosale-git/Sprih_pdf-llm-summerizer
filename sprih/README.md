## Approach
-used the encoder for the faiss , model - """ BAAI/bge-large-en-v1.5 """
-used the faiss for storing of the meta data and the vector data of the pdf text
-used the ocr space api for the ocr text  faster Retrieval
-used azure openai gpt 4o as LLM , can use the groq - llama 3.0
-used the serp api for images queries
-used again azure openai gpt 4o for images query generation and validation for the Retrieval images 
-used the load.csv for loading of the data and appending that data for the retriving
-due to the cost restrain used the ocr + llm logic , better accuracy if used direct vision based llm !


## PDF Information Extraction Pipeline

### Overview
- Fully automated pipeline that converts a 100-page physiology PDF into per-page study assets.
- Each page yields a 50–100 word summary, at least three flashcards, one high-quality image search query, and 5–10 vetted image URLs.
- OCR + FAISS embeddings feed Azure OpenAI GPT-4o for language outputs and SerpAPI for images. Results are stored under `outputs/` as JSON+CSV.

### Repository Layout
- `ocr_cvs.py` – renders each PDF page to an OCR.space upload and saves raw text into `data/CVS.json`.
- `index_ocr_faiss.py` – cleans/chunks OCR text, embeds with `BAAI/bge-large-en-v1.5`, writes `faiss_cvs.index` + metadata.
- `retrieve_ocr_faiss.py` – core engine for a single query or explicit page: retrieves chunks, calls Azure OpenAI GPT-4o, persists summaries/flashcards/image queries, fetches + validates Serp images.
- `run_full_pipeline.py` – orchestrates pages sequentially by invoking `retrieve_ocr_faiss.py` in `--page_mode`.
- `prompts/` – prompt documentation per submission brief.
- `outputs/` – materialized deliverables (`summaries`, `flashcards`, `image_queries`, `page_images` in both JSON and CSV).
- `data/` – raw PDF, OCR JSON, FAISS index, global Serp image cache.

### Setup
- Python 3.10+ recommended.
- `pip install -r requirements.txt`
- Create `.env` in repo root with:
  - `OCR_SPACE_API_KEY` – OCR.space single-page API key (alias `ocr_space_api` supported).
  - Azure OpenAI vars: `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, optional `AZURE_OPENAI_DEPLOYMENT` (default `gpt-4o`) and `AZURE_OPENAI_API_VERSION` (default `2024-02-01`).
  - `SERP_API_KEY` – SerpAPI key for Google Images.
  - Optional overrides: `EMBEDDING_MODEL_NAME`, `RERANKER_MODEL_NAME`.

### Usage
- **1. OCR**: `python ocr_cvs.py --start 1 --end 100` (resumable; writes/updates `data/CVS.json`).
- **2. Build FAISS**: `python index_ocr_faiss.py`
- **3a. Inspect a single page/query**:
  - Page mode: `python retrieve_ocr_faiss.py --query "Summarize page 5..." --page_mode --page_number 5 --use_gpt --fetch_images`
  - Semantic QA: omit `--page_mode`, optionally enable `--use_rerank`.
- **3b. Full batch**: `python run_full_pipeline.py --start_page 1 --end_page 100 --max_images 8 --image_retries 2`
  - Flags: `--dry_run` prints commands, `--image_retries` controls Serp retry loop with LLM QA.

### Outputs
- `outputs/summaries.json|csv` – summary text + source query + timestamp per page.
- `outputs/flashcards.json|csv` – list of Q/A pairs per page.
- `outputs/image_queries.json|csv` – image query text per page.
- `outputs/page_images.json|csv` – curated URLs, titles, sources (tied to page numbers).
- `data/image_results.json|csv` – raw Serp fetch log (global, not grouped per page).
- Running `retrieve_ocr_faiss.py` automatically syncs JSON ↔ CSV for the four deliverables.

### Prompt & Image Strategy
- Prompt instructions and rationale live in `prompts/prompt_documentation.md`.
- LLM-generated image queries target diagrammatic or instructional visuals; `validate_images_with_gpt()` double-checks Serp results and suggests refined queries when needed.

### Tips / Troubleshooting
- If FAISS/metadata lengths differ, rerun `index_ocr_faiss.py` (chunk sizes must match between scripts).
- OCR resumes automatically: rerun `ocr_cvs.py` only for missing pages; processed pages are skipped.
- Use `--dry_run` on `run_full_pipeline.py` when testing new environment variables to avoid burning LLM/Serp credits.
- For especially messy handwritten pages, consider swapping in a vision-capable LLM (e.g., GPT-4o mini with vision input) and replacing that page’s entry in `outputs/`.

### See the env.example for the key setup .