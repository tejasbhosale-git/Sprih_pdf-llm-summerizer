import json
import os
import re
from pathlib import Path
from typing import List, Dict

import faiss
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv


def load_ocr_json(json_path: Path) -> List[Dict]:
	if not json_path.exists():
		raise FileNotFoundError(f"OCR JSON not found: {json_path}")
	with json_path.open("r", encoding="utf-8") as f:
		data = json.load(f)
	if not isinstance(data, list):
		raise ValueError("OCR JSON must be a list of {page, data} objects")
	return data


def clean_text(text: str) -> str:
	"""Light cleanup for OCR text: normalize whitespace, strip noise characters."""
	text = text.replace("\u00a0", " ")
	text = re.sub(r"\s+", " ", text)
	return text.strip()


def chunk_text(text: str, max_chars: int = 800, overlap: int = 200) -> List[str]:
	"""
	Simple word-based chunking with character-budget and overlap.
	Keep in sync with retrieve_ocr_faiss.chunk_text.
	"""
	words = text.split()
	if not words:
		return []
	chunks: List[str] = []
	current: List[str] = []
	current_len = 0
	for word in words:
		word_len = len(word) + 1  # incl. space
		if current and current_len + word_len > max_chars:
			chunks.append(" ".join(current))
			if overlap > 0:
				# keep tail words up to ~overlap chars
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


def build_embeddings(texts: List[str], model_name: str) -> List[List[float]]:
	model = SentenceTransformer(model_name)
	embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
	return embeddings


def main() -> None:
	load_dotenv()

	project_root = Path(__file__).parent
	input_json = project_root / "data" / "CVS.json"
	index_out = project_root / "data" / "faiss_cvs.index"
	meta_out = project_root / "data" / "faiss_cvs_meta.json"

	# Model: bge-large-en-v1.5
	model_name = os.getenv("EMBEDDING_MODEL_NAME") or "BAAI/bge-large-en-v1.5"

	records = load_ocr_json(input_json)

	# Clean + chunk for better semantic search
	texts: List[str] = []
	metas: List[Dict] = []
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
			texts.append(chunk)
			metas.append({"page": page, "chunk": chunk_id})

	if not texts:
		raise ValueError("No valid OCR text found to index after cleaning/chunking")

	# Embed
	embeddings = build_embeddings(texts, model_name)

	# Create FAISS index (cosine similarity via inner product with normalized vectors)
	dimension = len(embeddings[0])
	index = faiss.IndexFlatIP(dimension)
	index.add(embeddings)

	# Ensure output directory
	index_out.parent.mkdir(parents=True, exist_ok=True)

	# Save index and metadata
	faiss.write_index(index, str(index_out))
	with meta_out.open("w", encoding="utf-8") as mf:
		json.dump(metas, mf, ensure_ascii=False, indent=2)

	print(f"Indexed {len(texts)} chunks using {model_name}")
	print(f"Index saved: {index_out}")
	print(f"Metadata saved: {meta_out}")


if __name__ == "__main__":
	main()


