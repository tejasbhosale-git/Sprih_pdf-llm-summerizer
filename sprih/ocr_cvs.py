import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from pypdf import PdfReader
import argparse
import tempfile
import io
from PIL import Image
import pypdfium2 as pdfium


def main() -> None:
	load_dotenv()

	api_key =  os.getenv("ocr_space_api") or os.getenv("OCR_SPACE_API_KEY")
	if not api_key:
		raise RuntimeError("Missing OCR_SPACE_API_KEY in environment (.env)")

	parser = argparse.ArgumentParser(description="OCR CVS.pdf with OCR.space, single-page uploads.")
	parser.add_argument("--start", type=int, default=1, help="Start page (1-based, inclusive)")
	parser.add_argument("--end", type=int, default=None, help="End page (1-based, inclusive)")
	args = parser.parse_args()

	project_root = Path(__file__).parent
	pdf_path = project_root / "data" / "CVS.pdf"
	if not pdf_path.exists():
		raise FileNotFoundError(f"Input PDF not found: {pdf_path}")

	output_path = project_root / "data" / "CVS.json"

	url = "https://api.ocr.space/parse/image"

	# Load existing JSON (append mode)
	existing: list[dict] = []
	if output_path.exists():
		try:
			with output_path.open("r", encoding="utf-8") as inp:
				loaded = json.load(inp)
				if isinstance(loaded, list):
					existing = loaded
		except Exception:
			existing = []

	already_done_pages = {int(item.get("page")) for item in existing if isinstance(item, dict) and "page" in item}

	# Count pages
	reader = PdfReader(str(pdf_path))
	total_pages = len(reader.pages)
	start_page = max(1, int(args.start or 1))
	end_page = min(total_pages, int(args.end) if args.end else total_pages)
	if start_page > end_page:
		raise ValueError("Start page cannot be greater than end page")

	headers = {"apikey": api_key}

	def append_batch(start_page_inclusive: int, parsed_results: list[dict]) -> None:
		for idx, page_entry in enumerate(parsed_results):
			page_num = start_page_inclusive + idx
			if page_num in already_done_pages:
				continue
			parsed_text = page_entry.get("ParsedText", "")
			existing.append({
				"page": page_num,
				"data": parsed_text,
			})
			already_done_pages.add(page_num)

	def ocr_space_call(file_tuple: tuple[str, object, str]) -> dict:
		data = {
			"OCREngine": 2,
			"language": "eng",
			"isTable": "true",
			"isOverlayRequired": "false",
			"scale": "true",
			"isCreateSearchablePdf": "false",
		}
		response = requests.post(url, headers=headers, data=data, files={"file": file_tuple}, timeout=600)
		try:
			response.raise_for_status()
		except requests.HTTPError as e:
			# Bubble 413 and similar to allow fallback logic
			raise
		return response.json()

	# Single-page uploads only; render each page to compressed JPEG to stay <1MB
	for page in range(start_page, end_page + 1):
		if page in already_done_pages:
			continue

		# Render page to image via pdfium
		pdf = pdfium.PdfDocument(str(pdf_path))
		try:
			page_view = pdf.get_page(page - 1)
			# Start with about 150 DPI equivalent scale
			bitmap = page_view.render(scale=2.0, rotation=0)
			img = bitmap.to_pil()
		finally:
			try:
				page_view.close()
			except Exception:
				pass

		# Convert to RGB JPEG
		if img.mode != "RGB":
			img = img.convert("RGB")

		def encode_jpeg_with_budget(image: Image.Image) -> bytes:
			# Aim under ~950 KB
			target_bytes = 950 * 1024
			quality = 75
			scale_factor = 1.0
			for _ in range(5):
				buf = io.BytesIO()
				image.save(buf, format="JPEG", quality=quality, optimize=True)
				data = buf.getvalue()
				if len(data) <= target_bytes:
					return data
				# If too big, reduce size
				scale_factor *= 0.85
				new_w = max(400, int(image.width * scale_factor))
				new_h = max(400, int(image.height * scale_factor))
				image = image.resize((new_w, new_h), Image.LANCZOS)
				quality = max(50, quality - 10)
			# Final attempt
			buf = io.BytesIO()
			image.save(buf, format="JPEG", quality=quality, optimize=True)
			return buf.getvalue()

		jpeg_bytes = encode_jpeg_with_budget(img)

		# Upload as image
		with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp_img:
			tmp_img.write(jpeg_bytes)
			tmp_img_path = Path(tmp_img.name)
		try:
			with tmp_img_path.open("rb") as f:
				result = ocr_space_call((f"CVS_{page}.jpg", f, "image/jpeg"))
			if isinstance(result, dict) and result.get("IsErroredOnProcessing"):
				err = result.get("ErrorMessage") or result.get("ErrorDetails") or "Unknown OCR error"
				raise RuntimeError(f"OCR.space error for page {page}: {err}")
			if not isinstance(result, dict) or "ParsedResults" not in result or not isinstance(result["ParsedResults"], list):
				raise RuntimeError(f"Unexpected OCR response for page {page}")
			append_batch(page, result["ParsedResults"])
		finally:
			try:
				tmp_img_path.unlink(missing_ok=True)
			except Exception:
				pass

		# Persist after each batch to support resume and preserve earlier data
		output_path.parent.mkdir(parents=True, exist_ok=True)
		with output_path.open("w", encoding="utf-8") as out:
			json.dump(sorted(existing, key=lambda x: x["page"]), out, ensure_ascii=False, indent=2)

	print(f"OCR complete. JSON saved to: {output_path}")


if __name__ == "__main__":
	main()


