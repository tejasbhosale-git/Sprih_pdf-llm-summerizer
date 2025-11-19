import argparse
import json
import subprocess
import sys
from pathlib import Path


def load_total_pages(data_path: Path) -> int:
	with data_path.open("r", encoding="utf-8") as f:
		data = json.load(f)
	if not isinstance(data, list):
		raise ValueError("data/CVS.json must contain a list of page objects.")
	pages = [int(item.get("page", 0)) for item in data if isinstance(item, dict) and item.get("page")]
	return max(pages) if pages else 0


def main() -> None:
	parser = argparse.ArgumentParser(description="Run the LLM/image pipeline across all pages.")
	parser.add_argument("--start_page", type=int, default=1, help="First page number to process")
	parser.add_argument("--end_page", type=int, help="Last page number to process (defaults to final page)")
	parser.add_argument("--max_images", type=int, default=8, help="Max images per page")
	parser.add_argument("--image_retries", type=int, default=2, help="Image refinement attempts per page")
	parser.add_argument("--dry_run", action="store_true", help="Print commands without executing")
	args = parser.parse_args()

	project_root = Path(__file__).parent
	data_path = project_root / "data" / "CVS.json"
	total_pages = load_total_pages(data_path)
	if total_pages == 0:
		raise ValueError("No pages found in data/CVS.json")

	start_page = max(1, args.start_page)
	end_page = args.end_page or total_pages
	end_page = min(end_page, total_pages)
	if start_page > end_page:
		raise ValueError("start_page cannot be greater than end_page")

	for page in range(start_page, end_page + 1):
		query = f"Summarize page {page} and produce flashcards and an illustrative image query."
		cmd = [
			sys.executable,
			str(project_root / "retrieve_ocr_faiss.py"),
			"--query",
			query,
			"--page_mode",
			"--page_number",
			str(page),
			"--use_gpt",
			"--fetch_images",
			"--max_images",
			str(args.max_images),
			"--image_retries",
			str(args.image_retries),
		]
		print(f"\n=== Processing page {page}/{end_page} ===")
		if args.dry_run:
			print("DRY RUN:", " ".join(cmd))
			continue
		result = subprocess.run(cmd, cwd=project_root)
		if result.returncode != 0:
			print(f"Command failed for page {page} with exit code {result.returncode}")
			break


if __name__ == "__main__":
	main()

