# Prompt Documentation

## Overview
The pipeline first OCRs the PDF into per-page JSON, embeds the chunks with FAISS, retrieves relevant text for each page, and then calls Azure OpenAI GPT-4o exactly once per page. The single LLM call simultaneously produces the 50–100 word summary, three flashcards, and one image-search query mandated by the brief. The generated query then drives SerpAPI to collect 5–10 vetted URLs, which, together with the LLM outputs, are persisted under `outputs/`.

## Prompt Inventory

### A. Page Summary + Flashcards + Image Query
- **Location**: `build_gpt_answer()` in `retrieve_ocr_faiss.py`
- **Model**: Azure OpenAI GPT-4o (via chat completions)

**System Message**

> You are an expert academic assistant.

**User Message Template**

```
Primary question: {query}

You are an expert academic assistant. Using the text below, focus on answering the primary question explicitly while performing these tasks:

1. Create a 50–100 word summary capturing essential meaning.

2. Generate 3 high-quality flashcards (Q&A pairs).

3. Produce a single highly relevant image search query (4–12 words) that would retrieve a diagram, chart, or illustration helping a student visualize the summary (e.g., "diagram comparing mitral stenosis vs aortic regurgitation"). Focus on educational graphics rather than generic doctor/patient scenes, but keep the wording simple enough for stock or medical illustration searches.

Rules:
- Do not hallucinate.
- Only use information from the text.
- Maintain educational value.
- Directly address the primary question in the summary and at least one flashcard.
- For the image query, focus on a realistic scene or object that visually represents the content and would exist as a stock photo.
- Output strictly in JSON format.

Response Format:
{
  "summary": "...",
  "flashcards": [
    {"question": "...", "answer": "..."},
    {"question": "...", "answer": "..."},
    {"question": "...", "answer": "..."}
  ],
  "image_query": "..."
}

Text:
---
{retrieved context chunks}
---
```

### B. Image QA / Refinement Prompt
- **Location**: `validate_images_with_gpt()` in `retrieve_ocr_faiss.py`
- **Model**: Azure OpenAI GPT-4o
- **Purpose**: After SerpAPI returns candidate images, GPT-4o verifies whether they match the intended visual. If not, it suggests an improved query which feeds the retry loop.

**System Message**

> You are a diligent QA assistant for medical education content.

**User Message Skeleton**

```
You are validating whether web image search results match the intended description.
Respond ONLY with JSON using this format:
{
  "match": true|false,
  "reason": "short explanation",
  "suggested_query": "better search query if match=false, else empty string"
}

Consider the query and the metadata list. Treat matches as true only if most entries very likely show the intended scene.

Query: {image_query}

Candidate images:
1. title='...', alt='...', source='...', url=...
2. ...
```

## Rationale & Design Notes
- **Single-call strategy**: Generating summary, flashcards, and image query in one prompt guarantees the three deliverables stay aligned and keeps token usage manageable for 100 pages.
- **Explicit JSON schema**: Early trials returned Markdown bullets that were hard to parse. Enforcing a strict JSON object eliminated ad-hoc parsing logic and supports deterministic CSV exports.
- **Primary question echo**: `run_full_pipeline.py` supplies page-specific instructions (e.g., “Summarize page 17…”). Echoing that string inside the prompt forces the model to mention page-specific focus and ties at least one flashcard back to the instruction.
- **Image guidance**: The instructions emphasize “diagram/chart/illustration” to avoid generic doctor/patient photos and improve suitability for educational imagery. We still mention “realistic scene” so the query remains compatible with stock-photo metadata.
- **QA loop**: The second prompt keeps SerpAPI results on-topic without manual review, and the JSON requirement makes it easy to detect whether a retry is needed.

## Iteration History
1. **v0** – Simple “summarize + flashcards + query” prompt. Output mixed Markdown and plain text, and summaries wandered past 150 words.
2. **v1** – Added JSON response format and 50–100 word constraint. Parsing stabilized, but image queries often described vague patient interactions.
3. **v2** – Added explicit examples (“diagram comparing…”) and requirement to address the primary question. This boosted relevance of flashcards and produced diagram-friendly search terms. Also introduced the image QA prompt plus retry loop to keep Serp results aligned.

## Future Enhancements
- Inject few-shot exemplars once we have trusted outputs to further standardize tone.
- Record prompt versions alongside outputs (e.g., in metadata) so future audits know which instruction set produced each page.
- Add automatic fallback to a vision-capable LLM for pages flagged as low OCR confidence.

