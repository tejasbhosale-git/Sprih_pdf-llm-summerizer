'''for 1 page only'''

import json
import os
import re
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from dotenv import load_dotenv
import argparse
import requests
import csv
from datetime import datetime
from openai import AzureOpenAI


def to_console(text: str) -> str:
	"""
	Best-effort conversion of Unicode text to something the Windows console can print
	without UnicodeEncodeError, by falling back to cp1252 and replacing unknown chars.
	"""
	try:
		return text.encode("cp1252", "replace").decode("cp1252", "replace")
	except Exception:
		return text.encode("ascii", "replace").decode("ascii", "replace")


def load_index_and_meta(index_path: Path, meta_path: Path) -> Tuple[faiss.Index, List[Dict]]:
	if not index_path.exists():
		raise FileNotFoundError(f"FAISS index not found: {index_path}")
	if not meta_path.exists():
		raise FileNotFoundError(f"FAISS metadata not found: {meta_path}")
	index = faiss.read_index(str(index_path))
	with meta_path.open("r", encoding="utf-8") as mf:
		meta = json.load(mf)
	if not isinstance(meta, list):
		raise ValueError("Metadata must be a list")
	return index, meta


def load_ocr_json(json_path: Path) -> List[Dict]:
	if not json_path.exists():
		raise FileNotFoundError(f"OCR JSON not found: {json_path}")
	with json_path.open("r", encoding="utf-8") as f:
		data = json.load(f)
	if not isinstance(data, list):
		raise ValueError("OCR JSON must be a list of {page, data} objects")
	return data


def clean_text(text: str) -> str:
	"""Mirror cleanup used in index_ocr_faiss.clean_text."""
	text = text.replace("\u00a0", " ")
	text = re.sub(r"\s+", " ", text)
	return text.strip()


def get_page_text(records: List[Dict], page_number: int) -> str:
	for item in records:
		try:
			page = int(item.get("page", -1))
		except Exception:
			page = -1
		if page == page_number:
			content = (item.get("data") or "").strip()
			cleaned = clean_text(content)
			if not cleaned:
				raise ValueError(f"Page {page_number} has no usable text content.")
			return cleaned
	raise ValueError(f"Page {page_number} not found in data/CVS.json")


def read_json_dict(path: Path) -> Dict:
	if not path.exists():
		return {}
	try:
		with path.open("r", encoding="utf-8") as f:
			data = json.load(f)
			if isinstance(data, dict):
				return data
	except Exception:
		pass
	return {}


def sync_output_csvs(project_root: Path) -> None:
	output_dir = project_root / "outputs"
	if not output_dir.exists():
		return

	def write_rows(csv_path: Path, fieldnames: List[str], rows: List[Dict]) -> None:
		with csv_path.open("w", encoding="utf-8", newline="") as cf:
			writer = csv.DictWriter(cf, fieldnames=fieldnames)
			writer.writeheader()
			for row in rows:
				writer.writerow(row)

	summaries = read_json_dict(output_dir / "summaries.json")
	summary_rows = []
	for page, payload in summaries.items():
		if isinstance(payload, dict):
			summary_rows.append(
				{
					"page": page,
					"summary": payload.get("summary", ""),
					"source_query": payload.get("source_query", ""),
					"updated_at": payload.get("updated_at", ""),
				}
			)
	summary_rows.sort(key=lambda r: int(r["page"]))
	write_rows(output_dir / "summaries.csv", ["page", "summary", "source_query", "updated_at"], summary_rows)

	flashcards = read_json_dict(output_dir / "flashcards.json")
	fc_rows = []
	for page, cards in flashcards.items():
		if isinstance(cards, list):
			for idx, card in enumerate(cards):
				if isinstance(card, dict):
					fc_rows.append(
						{
							"page": page,
							"card_index": idx,
							"question": card.get("question", ""),
							"answer": card.get("answer", ""),
						}
					)
	fc_rows.sort(key=lambda r: (int(r["page"]), r["card_index"]))
	write_rows(output_dir / "flashcards.csv", ["page", "card_index", "question", "answer"], fc_rows)

	image_queries = read_json_dict(output_dir / "image_queries.json")
	image_query_rows = []
	for page, payload in image_queries.items():
		if isinstance(payload, dict):
			image_query_rows.append(
				{
					"page": page,
					"image_query": payload.get("image_query", ""),
					"source_query": payload.get("source_query", ""),
					"updated_at": payload.get("updated_at", ""),
				}
			)
	image_query_rows.sort(key=lambda r: int(r["page"]))
	write_rows(output_dir / "image_queries.csv", ["page", "image_query", "source_query", "updated_at"], image_query_rows)

	page_images = read_json_dict(output_dir / "page_images.json")
	image_rows = []
	for page, images in page_images.items():
		if isinstance(images, list):
			for img in images:
				if isinstance(img, dict):
					image_rows.append(
						{
							"page": page,
							"url": img.get("url", ""),
							"title": img.get("title", ""),
							"context_link": img.get("context_link", ""),
							"user_name": img.get("user_name", ""),
							"source": img.get("source", ""),
						}
					)
	image_rows.sort(key=lambda r: (int(r["page"]), r["url"]))
	write_rows(
		output_dir / "page_images.csv",
		["page", "url", "title", "context_link", "user_name", "source"],
		image_rows,
	)


def chunk_text(text: str, max_chars: int = 800, overlap: int = 200) -> List[str]:
	"""
	Same chunking as index_ocr_faiss.chunk_text – keep in sync.
	"""
	words = text.split()
	if not words:
		return []
	chunks: List[str] = []
	current: List[str] = []
	current_len = 0
	for word in words:
		word_len = len(word) + 1
		if current and current_len + word_len > max_chars:
			chunks.append(" ".join(current))
			if overlap > 0:
				overlap_words: List[str] = []
				total = 0
				for w in reversed(current):
					total += len(w) + 1
					overlap_words.append(w)
					if total >= overlap:
						break
				current = list(reversed(overlap_words))
				current_len = sum(len(w) + 1 for w in current)
			else:
				current = []
				current_len = 0
		current.append(word)
		current_len += word_len
	if current:
		chunks.append(" ".join(current))
	return chunks


def build_query_embedding(text: str, model_name: str) -> List[float]:
	model = SentenceTransformer(model_name)
	embedding = model.encode([text], normalize_embeddings=True)
	return embedding


def get_azure_client() -> Tuple[AzureOpenAI, str]:
	endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
	api_key = os.getenv("AZURE_OPENAI_API_KEY")
	api_version = os.getenv("AZURE_OPENAI_API_VERSION") or "2024-02-01"
	model = os.getenv("AZURE_OPENAI_DEPLOYMENT") or "gpt-4o"
	if not endpoint or not api_key:
		raise RuntimeError("Missing AZURE_OPENAI_ENDPOINT or AZURE_OPENAI_API_KEY in environment")
	client = AzureOpenAI(api_key=api_key, api_version=api_version, azure_endpoint=endpoint)
	return client, model


def build_gpt_answer(
	query: str,
	results: List[Tuple[int, int, float, float | None, str]],
) -> str:
	"""
	Call Azure OpenAI GPT-4o with retrieved chunks as context and return a structured JSON answer.
	"""
	# Concatenate raw chunk text for PAGE_TEXT
	context_blocks = []
	for _, _, _, _, text in results:
		context_blocks.append(text)
	context_str = "\n\n".join(context_blocks)

	client, model = get_azure_client()

	messages = [
		{
			"role": "system",
			"content": "You are an expert academic assistant.",
		},
		{
			"role": "user",
			"content": (
				f"Primary question: {query}\n\n"
				"You are an expert academic assistant. Using the text below, focus on answering the primary question explicitly while performing these tasks:\n\n"
				"1. Create a 50–100 word summary capturing essential meaning.\n\n"
				"2. Generate 3 high-quality flashcards (Q&A pairs).\n\n"
				"3. Produce a single highly relevant image search query (4–12 words) that would retrieve a diagram, chart, or illustration helping a student visualize the summary (e.g., 'diagram comparing mitral stenosis vs aortic regurgitation'). "
				"Focus on educational graphics rather than generic doctor/patient scenes, but keep the wording simple enough for stock or medical illustration searches.\n\n\n"
				"Rules:\n"
				"- Do not hallucinate.\n"
				"- Only use information from the text.\n"
				"- Maintain educational value.\n"
				"- Directly address the primary question in the summary and at least one flashcard.\n"
				"- For the image query, focus on a realistic scene or object that visually represents the content and would exist as a stock photo.\n"
				"- Output strictly in JSON format.\n\n\n"
				"Response Format:\n"
				"{\n"
				'  "summary": "...",\n'
				'  "flashcards": [\n'
				'    {"question": "...", "answer": "..."},\n'
				'    {"question": "...", "answer": "..."},\n'
				'    {"question": "...", "answer": "..."}\n'
				"  ],\n"
				'  "image_query": "..."\n'
				"}\n\n\n"
				"Text:\n"
				"---\n"
				f"{context_str}\n"
				"---\n"
			),
		},
	]

	response = client.chat.completions.create(
		model=model,
		messages=messages,
		temperature=0.2,
		max_tokens=1024,
	)

	return response.choices[0].message.content or ""


def validate_images_with_gpt(image_query: str, images: List[Dict]) -> Tuple[bool, Optional[str], bool]:
	"""
	Ask GPT-4o whether the fetched images match the intended scene.
	Returns (is_match, suggested_query, validation_performed).
	"""
	if not images:
		return False, None, False

	prompt_header = (
		"You are a diligent QA assistant for medical education content.\n"
		"You are validating whether web image search results match the intended description.\n"
		"Respond ONLY with JSON using this format:\n"
		"{\n"
		'  "match": true|false,\n'
		'  "reason": "short explanation",\n'
		'  "suggested_query": "better search query if match=false, else empty string"\n'
		"}\n\n"
		"Consider the query and the metadata list. Treat matches as true only if most entries very likely show the intended scene."
	)

	lines = []
	for idx, img in enumerate(images[:10], start=1):
		lines.append(
			f"{idx}. title={img.get('title')!r}, alt={img.get('alt_description')!r}, "
			f"source={img.get('user_name')!r}, url={img.get('url')}"
		)
	metadata_block = "\n".join(lines)

	full_prompt = f"{prompt_header}\n\nQuery: {image_query}\n\nCandidate images:\n{metadata_block}\n"

	try:
		client, model = get_azure_client()
		response = client.chat.completions.create(
			model=model,
			messages=[
				{"role": "system", "content": "You are a diligent QA assistant for medical education content."},
				{"role": "user", "content": full_prompt},
			],
			temperature=0.0,
			max_tokens=400,
		)
		content = response.choices[0].message.content or ""
	except RuntimeError:
		return True, None, False

	try:
		payload = json.loads(content)
		is_match = bool(payload.get("match"))
		suggestion = payload.get("suggested_query") or ""
		suggestion = suggestion.strip() or None
		return is_match, suggestion, True
	except Exception:
		return True, None, True


def search_serp_images(query: str, desired_results: int = 8) -> List[Dict]:
	"""
	Query SerpAPI (Google Images engine) for pictures matching the query.
	Requires SERP_API_KEY in .env.
	"""
	api_key = os.getenv("SERP_API_KEY")
	if not api_key:
		raise RuntimeError("Missing SERP_API_KEY in environment (.env)")

	params = {
		"engine": "google_images",
		"q": query,
		"api_key": api_key,
		"safe": "active",
		"num": min(desired_results, 50),
	}

	resp = requests.get("https://serpapi.com/search", params=params, timeout=20)
	resp.raise_for_status()
	data = resp.json()
	results = data.get("images_results", []) or []

	images: List[Dict] = []
	for idx, item in enumerate(results):
		image_url = item.get("original") or item.get("image") or item.get("thumbnail")
		if not image_url:
			continue
		images.append(
			{
				"id": str(item.get("position") or item.get("link") or idx),
				"query": query,
				"url": image_url,
				"thumbnail": item.get("thumbnail"),
				"context_link": item.get("link"),
				"title": item.get("title"),
				"alt_description": item.get("title") or item.get("source") or "",
				"user_name": item.get("source") or item.get("displayed_link"),
				"source": "serpapi",
			}
		)
	return images


CLINICAL_KEYWORDS = [
	"doctor",
	"physician",
	"nurse",
	"clinician",
	"surgeon",
	"medical",
	"hospital",
	"clinic",
	"healthcare",
	"stethoscope",
	"checkup",
	"examination",
]
NECK_KEYWORDS = [
	"neck",
	"throat",
	"jugular",
	"carotid",
	"sternal",
]
FORBIDDEN_KEYWORDS = [
	"dental",
	"dentist",
	"orthodont",
	"nose",
	"nasal",
	"suction",
	"baby",
	"child",
	"infant",
	"newborn",
	"surgery",
	"operation",
	"operating room",
	"scalpel",
	"massage",
	"spa",
	"makeup",
	"yoga",
]


def is_relevant_image(img: Dict) -> bool:
	alt_text = (img.get("alt_description") or "").lower()
	query_text = (img.get("query") or "").lower()
	text = f"{alt_text} {query_text}".strip()

	if any(word in alt_text for word in FORBIDDEN_KEYWORDS):
		return False

	has_clinical = any(word in text for word in CLINICAL_KEYWORDS)
	has_neck = any(word in text for word in NECK_KEYWORDS)

	return has_clinical and has_neck


def fetch_relevant_serp_images(primary_query: str, max_results: int) -> List[Dict]:
	"""
	Run one or more SerpAPI image searches, filter by keywords, and return up to max_results relevant images.
	"""
	primary_query = primary_query.strip()
	candidate_queries = [primary_query]
	if "neck" not in primary_query.lower():
		candidate_queries.append(f"{primary_query} neck examination")
	candidate_queries.extend([
		"doctor examining patient's neck in hospital bed",
		"medical student palpating patient's throat with stethoscope",
	])

	relevant: List[Dict] = []
	fallback: List[Dict] = []
	seen_ids: set[str] = set()

	for q in candidate_queries:
		results = search_serp_images(q, max_results * 2)
		for img in results:
			img_id = img.get("id")
			if not img_id or img_id in seen_ids:
				continue
			seen_ids.add(img_id)
			if is_relevant_image(img):
				relevant.append(img)
			else:
				fallback.append(img)
		if len(relevant) >= max_results:
			break

	if len(relevant) < max_results:
		relevant.extend(fallback[: max_results - len(relevant)])

	return relevant[:max_results]


def store_image_results(
	project_root: Path,
	images: List[Dict],
	json_name: str = "image_results.json",
	csv_name: str = "image_results.csv",
	page: Optional[int] = None,
) -> int:
	"""Append image results to JSON and CSV files under data/. Returns number of new records stored."""
	if not images:
		return 0
	data_dir = project_root / "data"
	data_dir.mkdir(parents=True, exist_ok=True)

	json_path = data_dir / json_name
	existing: List[Dict] = []
	existing_urls: set[str] = set()
	existing_ids: set[str] = set()
	if json_path.exists():
		try:
			with json_path.open("r", encoding="utf-8") as jf:
				existing = json.load(jf)
				if not isinstance(existing, list):
					existing = []
		except Exception:
			existing = []
	for entry in existing:
		url = entry.get("url")
		if url:
			existing_urls.add(url)
		img_id = entry.get("id")
		if img_id:
			existing_ids.add(str(img_id))

	new_images: List[Dict] = []
	for img in images:
		url = img.get("url")
		img_id = img.get("id")
		if url and url in existing_urls:
			continue
		if (not url) and img_id and str(img_id) in existing_ids:
			continue
		new_images.append(img)
		if url:
			existing_urls.add(url)
		if img_id:
			existing_ids.add(str(img_id))

	if not new_images:
		return 0

	existing.extend(new_images)
	with json_path.open("w", encoding="utf-8") as jf:
		json.dump(existing, jf, ensure_ascii=False, indent=2)

	csv_path = data_dir / csv_name
	file_exists = csv_path.exists()
	fieldnames = ["query", "url", "id", "alt_description", "user_name", "source"]
	with csv_path.open("a", encoding="utf-8", newline="") as cf:
		writer = csv.DictWriter(cf, fieldnames=fieldnames)
		if not file_exists:
			writer.writeheader()
		for img in new_images:
			row = {k: img.get(k) for k in fieldnames}
			writer.writerow(row)

	if page is not None:
		record_page_images(project_root, page, new_images)

	return len(new_images)


def persist_llm_outputs(
	page: Optional[int], llm_payload: Dict, source_query: str, project_root: Path
) -> None:
	if page is None or not isinstance(llm_payload, dict):
		return

	output_dir = project_root / "outputs"
	output_dir.mkdir(parents=True, exist_ok=True)

	def load_json(path: Path) -> Dict:
		if not path.exists():
			return {}
		try:
			with path.open("r", encoding="utf-8") as f:
				data = json.load(f)
				if isinstance(data, dict):
					return data
		except Exception:
			pass
		return {}

	def write_json(path: Path, data: Dict) -> None:
		with path.open("w", encoding="utf-8") as f:
			json.dump(data, f, ensure_ascii=False, indent=2)

	page_key = str(page)
	timestamp = datetime.utcnow().isoformat() + "Z"

	summary = llm_payload.get("summary")
	if summary:
		summary_path = output_dir / "summaries.json"
		summary_data = load_json(summary_path)
		summary_data[page_key] = {
			"summary": summary,
			"source_query": source_query,
			"updated_at": timestamp,
		}
		write_json(summary_path, summary_data)

	flashcards = llm_payload.get("flashcards")
	if isinstance(flashcards, list) and flashcards:
		flashcards_path = output_dir / "flashcards.json"
		flashcards_data = load_json(flashcards_path)
		flashcards_data[page_key] = flashcards
		write_json(flashcards_path, flashcards_data)

	image_query = llm_payload.get("image_query")
	if image_query:
		image_query_path = output_dir / "image_queries.json"
		image_query_data = load_json(image_query_path)
		image_query_data[page_key] = {
			"image_query": image_query,
			"source_query": source_query,
			"updated_at": timestamp,
		}
		write_json(image_query_path, image_query_data)


def record_page_images(project_root: Path, page: int, images: List[Dict]) -> None:
	if page is None or not images:
		return
	output_dir = project_root / "outputs"
	output_dir.mkdir(parents=True, exist_ok=True)
	path = output_dir / "page_images.json"
	data: Dict[str, List[Dict]] = {}
	if path.exists():
		try:
			with path.open("r", encoding="utf-8") as f:
				data = json.load(f)
				if not isinstance(data, dict):
					data = {}
		except Exception:
			data = {}
	key = str(page)
	existing_list = data.get(key, [])
	existing_urls = {item.get("url") for item in existing_list if isinstance(item, dict)}
	for img in images:
		url = img.get("url")
		if url and url in existing_urls:
			continue
		existing_list.append(
			{
				"url": url,
				"title": img.get("title"),
				"context_link": img.get("context_link"),
				"user_name": img.get("user_name"),
				"source": img.get("source"),
			}
		)
		if url:
			existing_urls.add(url)
	data[key] = existing_list
	with path.open("w", encoding="utf-8") as f:
		json.dump(data, f, ensure_ascii=False, indent=2)


def main() -> None:
	load_dotenv()

	parser = argparse.ArgumentParser(description="Retrieve OCR text by semantic search over FAISS index or process full pages.")
	parser.add_argument("--query", type=str, required=True, help="Search query text or instruction for the page")
	parser.add_argument("--top_k", type=int, default=5, help="Number of results to return after optional reranking")
	parser.add_argument("--faiss_k", type=int, default=30, help="Number of FAISS candidates to retrieve before reranking")
	parser.add_argument("--use_rerank", action="store_true", help="Use cross-encoder reranker on FAISS candidates")
	parser.add_argument("--use_gpt", action="store_true", help="Call Azure OpenAI GPT-4o with retrieved chunks as context")
	parser.add_argument(
		"--fetch_images",
		action="store_true",
		help="Use LLM-generated image query to fetch image URLs (SerpAPI) and store them in JSON/CSV",
	)
	parser.add_argument("--max_images", type=int, default=8, help="Maximum number of image URLs to fetch from SerpAPI")
	parser.add_argument(
		"--image_retries",
		type=int,
		default=2,
		help="How many times to refine the image query when validation fails",
	)
	parser.add_argument(
		"--page_mode",
		action="store_true",
		help="If set, bypass vector search and summarize a specific page from data/CVS.json",
	)
	parser.add_argument(
		"--page_number",
		type=int,
		help="Page number to process when using --page_mode",
	)
	args = parser.parse_args()

	project_root = Path(__file__).parent
	index_path = project_root / "data" / "faiss_cvs.index"
	meta_path = project_root / "data" / "faiss_cvs_meta.json"
	ocr_json_path = project_root / "data" / "CVS.json"

	model_name = os.getenv("EMBEDDING_MODEL_NAME") or "BAAI/bge-large-en-v1.5"
	reranker_model_name = os.getenv("RERANKER_MODEL_NAME") or "BAAI/bge-reranker-large"

	index, meta = load_index_and_meta(index_path, meta_path)
	records = load_ocr_json(ocr_json_path)

	# Rebuild cleaned chunks in the same order as indexing
	chunk_texts: List[str] = []
	chunk_metas: List[Dict] = []
	if not args.page_mode:
		for item in records:
			if not isinstance(item, dict):
				continue
			page = int(item.get("page", -1))
			content = (item.get("data") or "").strip()
			if page < 1 or not content:
				continue
			cleaned = clean_text(content)
			for chunk_id, chunk in enumerate(chunk_text(cleaned)):
				if not chunk:
					continue
				chunk_texts.append(chunk)
				chunk_metas.append({"page": page, "chunk": chunk_id})

		if len(chunk_texts) != len(meta):
			raise ValueError("Chunking mismatch with index metadata; re-run index_ocr_faiss.py")

	results: List[Tuple[int, int, float, float | None, str]] = []
	target_page: Optional[int] = None

	if args.page_mode:
		if args.page_number is None:
			raise ValueError("--page_mode requires --page_number")
		page_text = get_page_text(records, args.page_number)
		results = [(args.page_number, 0, 1.0, None, page_text)]
		target_page = args.page_number
	else:
		# Query via FAISS
		query_vec = build_query_embedding(args.query, model_name)
		k_faiss = max(args.top_k, args.faiss_k)
		D, I = index.search(query_vec, k=k_faiss)
		indices = I[0] if len(I) else []
		scores = D[0] if len(D) else []

		# Collect candidate results
		candidates: List[Tuple[int, int, float, str]] = []
		for pos, idx in enumerate(indices):
			if idx < 0 or idx >= len(meta):
				continue
			meta_entry = meta[idx]
			page = int(meta_entry.get("page", -1))
			chunk_id = int(meta_entry.get("chunk", -1))
			text = chunk_texts[idx] if idx < len(chunk_texts) else ""
			score = float(scores[pos]) if pos < len(scores) else 0.0
			if not text:
				continue
			candidates.append((page, chunk_id, score, text))

		if args.use_rerank and candidates:
			# Cross-encoder reranking
			reranker = CrossEncoder(reranker_model_name)
			pairs = [(args.query, c[3]) for c in candidates]
			rerank_scores = reranker.predict(pairs)
			# Attach rerank score and sort
			enriched = []
			for c, r_score in zip(candidates, rerank_scores):
				page, chunk_id, faiss_score, text = c
				enriched.append((page, chunk_id, faiss_score, float(r_score), text))
			enriched.sort(key=lambda x: x[3], reverse=True)
			results = enriched[: args.top_k]
		else:
			# No reranking; keep FAISS order
			enriched = [(p, c, s, None, t) for (p, c, s, t) in candidates]
			results = enriched[: args.top_k]

		target_page = results[0][0] if results else None

	# Print results
	for rank, (page, chunk_id, faiss_score, rerank_score, text) in enumerate(results, start=1):
		snippet = to_console(text[:400].replace("\n", " "))
		if rerank_score is not None:
			print(
				f"{rank}. page={page} chunk={chunk_id} faiss={faiss_score:.4f} "
				f"rerank={rerank_score:.4f}"
			)
		else:
			print(f"{rank}. page={page} chunk={chunk_id} faiss={faiss_score:.4f}")
		print(f"   {snippet}")

	# Optional: call GPT-4o with retrieved chunks as context
	answer_json = None
	if args.use_gpt and results:
		print("\n----- GPT-4o ANSWER -----")
		try:
			answer = build_gpt_answer(args.query, results)
			print(to_console(answer))
			try:
				# Strip optional Markdown code fences (``` or ```json ... ```)
				clean = answer.strip()
				if clean.startswith("```"):
					lines = clean.splitlines()
					if lines and lines[0].startswith("```"):
						lines = lines[1:]
					if lines and lines[-1].startswith("```"):
						lines = lines[:-1]
					clean = "\n".join(lines)
				answer_json = json.loads(clean)
			except Exception:
				answer_json = None
		except Exception as e:
			print(f"Failed to call GPT-4o: {e}")
		else:
			if isinstance(answer_json, dict):
				try:
					persist_llm_outputs(target_page, answer_json, args.query, project_root)
					sync_output_csvs(project_root)
				except Exception as persist_err:
					print(f"Failed to persist LLM outputs: {persist_err}")

	# Optional: call Unsplash using image_query and store URLs
	if args.fetch_images:
		image_query = None
		if isinstance(answer_json, dict):
			image_query = answer_json.get("image_query")
		if not image_query:
			print("No image_query found in LLM answer; skipping image fetch.")
		else:
			try:
				retries = max(0, args.image_retries)
				current_query = str(image_query).strip()
				images: List[Dict] = []
				validation_note = ""
				for attempt in range(retries + 1):
					images = fetch_relevant_serp_images(current_query, max_results=args.max_images)
					if not images:
						raise RuntimeError(f"SerpAPI returned no images for query '{current_query}'")
					is_match, suggestion, validated = validate_images_with_gpt(current_query, images)
					if validated:
						validation_note = " (GPT-4o validated)"
					else:
						validation_note = " (validation skipped)"
					if is_match or not suggestion:
						break
					if attempt == retries:
						break
					print(
						f"Image QA suggested refining query to: {suggestion}. "
						f"Retrying ({attempt + 1}/{retries})..."
					)
					current_query = suggestion
				stored_count = store_image_results(project_root, images, page=target_page)
				try:
					sync_output_csvs(project_root)
				except Exception as sync_err:
					print(f"Failed to sync CSV outputs: {sync_err}")
				print(
					f"\nStored {stored_count} image URLs (SerpAPI) to data/image_results.json and data/image_results.csv"
					f"{validation_note}"
				)
			except Exception as e:
				print(f"Failed to fetch/store images: {e}")


if __name__ == "__main__":
	main()


