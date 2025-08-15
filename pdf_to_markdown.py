#!/usr/bin/env python3
"""
PDF to Markdown Converter (Obsidian-friendly)

- Scans an inbox directory for PDFs
- Converts PDFs to Markdown using EasyOCR or Docling engines
- Automatic language detection between English and Hungarian
- Writes one Markdown per PDF into processed/ with YAML frontmatter
- Supports resume/appending missing pages (EasyOCR only)
- Moves processed PDFs to processed/ after success
- Logs plain text events to logs/run.log

Usage example:
  python pdf_to_markdown.py --engine docling --device mps --image-export-mode placeholder --table-extraction-mode accurate

Dependencies:
  - For EasyOCR: torch, easyocr, pdf2image (requires system Poppler: brew install poppler)
  - For Docling: docling, pypdfium2
"""
import argparse
import concurrent.futures
import datetime as dt
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import warnings
import subprocess
import tempfile

# Imports must be at top per guidelines
try:
    import easyocr
except Exception as e:
    easyocr = None  # defer error until runtime

try:
    import torch
except Exception:
    torch = None

try:
    from pdf2image import convert_from_path
except Exception:
    convert_from_path = None

try:
    import pypdfium2
except Exception:
    pypdfium2 = None


# Suppress noisy PyTorch DataLoader warning on macOS/MPS about pin_memory
warnings.filterwarnings(
    "ignore",
    message=".*'pin_memory' argument is set as true but not supported on MPS.*",
    category=UserWarning,
)


# -----------------------------
# Data structures
# -----------------------------
@dataclass
class Config:
    inbox: Path
    processed: Path
    failed: Path
    logs_dir: Path
    log_file: Path
    state_file: Path
    dpi: int
    workers: int
    gpu_pref: str  # "auto" | "cpu" | "cuda"
    resume: bool
    probe_pages: int
    image_only_action: str  # "skip" | "note" (note not implemented yet)
    min_text_chars: int
    min_boxes: int
    min_conf: float
    engine: str  # "easyocr" | "docling"
    docling_device: str  # "auto" | "cpu" | "cuda" | "mps"
    docling_image_mode: str  # "placeholder" | "referenced" | "embedded"
    docling_table_mode: str  # "fast" | "accurate"
    fix_markdown_lint: bool  # whether to apply markdown linting fixes


# -----------------------------
# Utilities
# -----------------------------
TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S%z"


def now_iso() -> str:
    # Use local time per user's environment
    return dt.datetime.now().astimezone().strftime(TIMESTAMP_FORMAT)


def log_message(config: Config, message: str) -> None:
    config.logs_dir.mkdir(parents=True, exist_ok=True)
    line = f"{now_iso()} | {message}\n"
    with config.log_file.open("a", encoding="utf-8") as f:
        f.write(line)


def load_processing_state(config: Config) -> dict:
    if config.state_file.exists():
        try:
            with config.state_file.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_processing_state(config: Config, state: dict) -> None:
    config.logs_dir.mkdir(parents=True, exist_ok=True)
    tmp = config.state_file.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    tmp.replace(config.state_file)


def validate_dependencies(config: "Config") -> None:
    from shutil import which
    if config.engine == "easyocr":
        missing = []
        if easyocr is None:
            missing.append("easyocr")
        if convert_from_path is None:
            missing.append("pdf2image")
        if missing:
            raise RuntimeError(
                "Missing Python dependencies: " + ", ".join(missing) +
                "\nInstall with: pip install easyocr pdf2image torch"
            )
        # Poppler check: ensure pdftoppm is available in PATH (mac via Homebrew)
        if which("pdftoppm") is None:
            raise RuntimeError(
                "Poppler not found (pdftoppm missing). Install via Homebrew: brew install poppler"
            )
    else:
        # Docling path: ensure docling CLI exists
        if which("docling") is None:
            raise RuntimeError(
                "Docling CLI not found. Install in your environment: pip install docling"
            )


# -----------------------------
# OCR
# -----------------------------

def pick_device(gpu_preference: str) -> Tuple[str, bool]:
    """Return (device_label, use_gpu_flag_for_easyocr)
    Note: EasyOCR gpu flag supports CUDA; MPS (Apple Silicon) is generally not supported via gpu=True.
    We fallback to CPU on non-CUDA platforms.
    """
    device = "cpu"
    gpu_flag = False

    if gpu_preference == "cpu":
        return device, gpu_flag

    # Try CUDA
    if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available():
        device = "cuda"
        gpu_flag = True
        return device, gpu_flag

    # MPS check (Apple Silicon): EasyOCR doesn't expose MPS cleanly; use CPU
    if gpu_preference == "cuda":
        # user forced CUDA but not available
        return device, gpu_flag

    # auto fallback to cpu
    return device, gpu_flag


@dataclass
class TextExtractionResult:
    text: str
    avg_conf: float
    box_count: int


def extract_text_from_image(reader: "easyocr.Reader", image) -> TextExtractionResult:
    # Convert PIL Image to numpy array for EasyOCR
    if hasattr(image, "mode"):
        img_np = np.array(image.convert("RGB"))
    else:
        img_np = image  # assume it's already a numpy array
    # EasyOCR result: list of [bbox, text, confidence]
    res = reader.readtext(img_np, detail=1, paragraph=False)
    texts = []
    confs = []
    for item in res:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        _, t, c = item
        if isinstance(t, str):
            texts.append(t)
        try:
            confs.append(float(c))
        except Exception:
            pass
    page_text = "\n".join(texts)
    avg_conf = sum(confs) / len(confs) if confs else 0.0
    return TextExtractionResult(text=page_text, avg_conf=avg_conf, box_count=len(res))


def convert_pdf_to_images(pdf_path: Path, dpi: int) -> List:
    # Returns a list of PIL Images
    images = convert_from_path(str(pdf_path), dpi=dpi)
    return images


def get_pdf_page_count(pdf_path: Path) -> int:
    """Return the number of pages using pypdfium2 if available; fallback to 0."""
    try:
        if pypdfium2 is None:
            return 0
        doc = pypdfium2.PdfDocument(str(pdf_path))
        return len(doc)
    except Exception:
        return 0


def detect_document_language(images: List, language_detection_pages: int, use_gpu_acceleration: bool) -> Tuple[str, float, float, float, float, float, float, float, float, int, int, int, int]:
    pages = images[:max(1, language_detection_pages)]

    ACCENTED = set("éáőúűóüöíÉÁŐÚŰÓÜÖÍ")
    # Minimal stopword lists (hand-picked frequent terms)
    EN_STOP = set(
        "the of and to in a is that for on with as by it are be this from at an or was have not which were has but can also their more one we you your our all any will if about into no".split()
    )
    HU_STOP = set(
        "a az és hogy egy nem van is meg mint ha vagy volt ezt azt már még aki akié akik akiké akihez akkor alatt által amit arról aztán azok azoknak azzal be ben benne között vagyok voltak lesz lesznek igen nem igenis hanem hanemis de mert".split()
    )

    def calculate_accent_ratio(text: str) -> float:
        if not text:
            return 0.0
        letters = [ch for ch in text if ch.isalpha()]
        if not letters:
            return 0.0
        acc = sum(1 for ch in letters if ch in ACCENTED)
        return acc / max(1, len(letters))

    def calculate_stopword_rate(text: str, lang: str) -> float:
        if not text:
            return 0.0
        txt = text.lower()
        # Simple tokenization: split on non-letters, include accented ranges
        tokens = re.findall(r"[A-Za-zÁ-ÖØ-öø-ÿŐőŰű]+", txt)
        if not tokens:
            return 0.0
        if lang == "en":
            sw = EN_STOP
        else:
            sw = HU_STOP
        hits = sum(1 for t in tokens if t in sw)
        return hits / max(1, len(tokens))

    def probe(lang: str) -> Tuple[float, float, float, int, int]:
        reader = easyocr.Reader([lang], gpu=use_gpu_acceleration)
        confs: List[float] = []
        texts: List[str] = []
        boxes_sum = 0
        for img in pages:
            res = extract_text_from_image(reader, img)
            confs.append(res.avg_conf)
            texts.append(res.text)
            boxes_sum += int(res.box_count)
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        combined_text = "\n".join(texts)
        ratio = calculate_accent_ratio(combined_text)
        sw_rate = calculate_stopword_rate(combined_text, lang)
        return avg_conf, ratio, sw_rate, len(combined_text), boxes_sum

    en_conf, en_ratio, en_sw, en_chars, en_boxes = probe("en")
    hu_conf, hu_ratio, hu_sw, hu_chars, hu_boxes = probe("hu")

    # Decide purely based on diacritics (Hungarian accented characters) ratio
    en_score = en_ratio
    hu_score = hu_ratio

    picked = "en" if en_score >= hu_score else "hu"
    # Return confidences, ratios, and scores for logging
    return picked, en_conf, hu_conf, en_ratio, hu_ratio, en_sw, hu_sw, en_score, hu_score, en_chars, hu_chars, en_boxes, hu_boxes


# -----------------------------
# Markdown writer
# -----------------------------

def build_frontmatter(title: str, rel_pdf_link: str, lang: str, page_count: int) -> str:
    ts = now_iso()
    fm = (
        "---\n"
        f"title: {title}\n"
        f"source: [{title}]({rel_pdf_link})\n"
        f"detected_language: {lang}\n"
        f"page_count: {page_count}\n"
        f"processed_at: {ts}\n"
        "---\n\n"
    )
    return fm


def parse_existing_pages(md_path: Path) -> int:
    if not md_path.exists():
        return 0
    try:
        text = md_path.read_text(encoding="utf-8")
    except Exception:
        return 0
    # Count sections starting with "## Page "
    pages = re.findall(r"^## Page (\d+)$", text, flags=re.MULTILINE)
    if not pages:
        return 0
    nums = [int(p) for p in pages]
    return max(nums)


def append_markdown(md_path: Path, content: str) -> None:
    with md_path.open("a", encoding="utf-8") as f:
        f.write(content)


def fix_markdown_linting(content: str) -> str:
    """Apply markdown linting fixes to content."""
    lines = content.split('\n')
    fixed_lines = []
    
    for i, line in enumerate(lines):
        # Fix missing space after # in headings
        if line.startswith('#') and not line.startswith('# ') and len(line) > 1:
            # Count the # characters
            hash_count = 0
            for char in line:
                if char == '#':
                    hash_count += 1
                else:
                    break
            # Add space after hashes if missing
            if hash_count < len(line) and line[hash_count] != ' ':
                line = '#' * hash_count + ' ' + line[hash_count:]
        
        # Remove trailing punctuation from headings (: ; . ! ?)
        if line.startswith('#'):
            line = line.rstrip(':;.!?').rstrip()
        
        fixed_lines.append(line)
    
    # Join lines back
    content = '\n'.join(fixed_lines)
    
    # Fix list spacing - ensure lists are surrounded by blank lines
    lines = content.split('\n')
    fixed_lines = []
    
    for i, line in enumerate(lines):
        # Check if current line is a list item
        is_list_item = line.strip().startswith(('- ', '* ', '+ ')) or (line.strip() and line.strip()[0].isdigit() and '. ' in line.strip()[:5])
        
        # Check if previous line is a list item
        prev_is_list = i > 0 and (lines[i-1].strip().startswith(('- ', '* ', '+ ')) or (lines[i-1].strip() and lines[i-1].strip()[0].isdigit() and '. ' in lines[i-1].strip()[:5]))
        
        # Check if next line is a list item
        next_is_list = i < len(lines) - 1 and (lines[i+1].strip().startswith(('- ', '* ', '+ ')) or (lines[i+1].strip() and lines[i+1].strip()[0].isdigit() and '. ' in lines[i+1].strip()[:5]))
        
        # Add blank line before first list item if needed
        if is_list_item and not prev_is_list and i > 0 and lines[i-1].strip() != '':
            fixed_lines.append('')
        
        fixed_lines.append(line)
        
        # Add blank line after last list item if needed
        if is_list_item and not next_is_list and i < len(lines) - 1 and lines[i+1].strip() != '':
            fixed_lines.append('')
    
    content = '\n'.join(fixed_lines)
    
    # Ensure file ends with exactly one newline
    content = content.rstrip('\n') + '\n'
    
    return content


# -----------------------------
# Core processing
# -----------------------------

def convert_pdf_to_markdown(config: Config, pdf_path: Path) -> None:
    pdf_filename = pdf_path.stem
    markdown_output_path = config.processed / f"{pdf_filename}.md"

    log_message(config, f"START {pdf_path}")
    images = convert_pdf_to_images(pdf_path, config.dpi)
    total_pages = len(images)

    device_label, gpu_flag = pick_device(config.gpu_pref)
    log_message(config, f"DEVICE {device_label}")

    # Probe language on first page
    det = detect_document_language(images, config.probe_pages, gpu_flag)
    # Unpack results
    (lang, en_conf, hu_conf, en_ratio, hu_ratio, en_sw, hu_sw, en_score, hu_score, en_chars, hu_chars, en_boxes, hu_boxes) = det
    log_message(
        config,
        (
            f"PROBE lang={lang} "
            f"en_conf={en_conf:.3f} hu_conf={hu_conf:.3f} "
            f"en_acc_ratio={en_ratio:.3f} hu_acc_ratio={hu_ratio:.3f} "
            f"en_sw={en_sw:.3f} hu_sw={hu_sw:.3f} "
            f"en_score={en_score:.3f} hu_score={hu_score:.3f} "
            f"en_chars={en_chars} hu_chars={hu_chars} en_boxes={en_boxes} hu_boxes={hu_boxes}"
        ),
    )

    # Image-only detection (prior to writing any output)
    max_chars = max(en_chars, hu_chars)
    max_boxes = max(en_boxes, hu_boxes)
    max_conf = max(en_conf, hu_conf)
    max_sw = max(en_sw, hu_sw)
    image_only = (
        (max_chars < config.min_text_chars and max_boxes < config.min_boxes)
        or (max_conf < config.min_conf and max_sw < 0.005)
    )
    if image_only and config.image_only_action == "skip":
        log_message(
            config,
            (
                f"IMAGE_ONLY chars={max_chars} boxes={max_boxes} conf={max_conf:.3f} sw={max_sw:.3f} action=skip"
            ),
        )
        # Move the file to failed/ to mark it unprocessed
        moved = move_to_failed_dir(config, pdf_path)
        log_message(config, f"MOVED {pdf_path} -> {moved}")
        return

    if config.engine == "docling":
        # Use Docling CLI to convert to Markdown in a temporary output dir, then prepend our frontmatter.
        with tempfile.TemporaryDirectory(prefix="docling_") as tmpdir:
            out_dir = Path(tmpdir)
            cmd = [
                "docling",
                "--to", "md",
                "--ocr",
                "--ocr-lang", lang,
                "--table-mode", config.docling_table_mode,
                "--image-export-mode", config.docling_image_mode,
                "--device", config.docling_device,
                "--output", str(out_dir),
                str(pdf_path),
            ]
            log_message(config, "DOCLING_CMD " + " ".join(cmd))
            subprocess.run(cmd, check=True)

            # Find the generated Markdown file
            md_files = list(out_dir.rglob("*.md"))
            if not md_files:
                raise RuntimeError("Docling did not produce a Markdown file")
            docling_markdown_file = md_files[0]
            md_body = docling_markdown_file.read_text(encoding="utf-8")

        # Build frontmatter and write final Markdown
        rel_pdf_link = pdf_path.name
        page_count = get_pdf_page_count(pdf_path) or total_pages
        frontmatter = build_frontmatter(pdf_filename, rel_pdf_link, lang, page_count)
        final_content = frontmatter + md_body
        
        # Apply markdown linting fixes if enabled
        if config.fix_markdown_lint:
            final_content = fix_markdown_linting(final_content)
        
        markdown_output_path.write_text(final_content, encoding="utf-8")

        # Update state as completed
        state = load_processing_state(config)
        state[str(pdf_path)] = {"completed_pages": page_count, "total_pages": page_count}
        save_processing_state(config, state)
        log_message(config, f"FINISH {pdf_path}")
        return

    # Prepare writer (EasyOCR path)
    already_pages = parse_existing_pages(markdown_output_path) if config.resume else 0
    start_page_idx = already_pages  # zero-based index to start

    if not markdown_output_path.exists():
        # PDF and MD will live side-by-side in processed/
        rel_pdf_link = pdf_path.name  # relative link within processed/
        frontmatter = build_frontmatter(pdf_filename, rel_pdf_link, lang, total_pages)
        append_markdown(markdown_output_path, frontmatter)

    # Create reader once for chosen language
    reader = easyocr.Reader([lang], gpu=gpu_flag)

    # Process pages sequentially
    for i in range(start_page_idx, total_pages):
        page_no = i + 1
        log_message(config, f"PAGE {pdf_filename} {page_no}/{total_pages}")
        res = extract_text_from_image(reader, images[i])
        section = f"## Page {page_no}\n\n{res.text}\n\n"
        append_markdown(markdown_output_path, section)

        # Update state
        state = load_processing_state(config)
        state[str(pdf_path)] = {"completed_pages": page_no, "total_pages": total_pages}
        save_processing_state(config, state)

    # Apply markdown linting fixes if enabled (EasyOCR path)
    if config.fix_markdown_lint:
        content = markdown_output_path.read_text(encoding="utf-8")
        fixed_content = fix_markdown_linting(content)
        markdown_output_path.write_text(fixed_content, encoding="utf-8")

    log_message(config, f"FINISH {pdf_path}")


def move_to_processed_dir(config: Config, original_pdf: Path) -> Path:
    target = config.processed / original_pdf.name
    config.processed.mkdir(parents=True, exist_ok=True)
    if original_pdf.resolve() == target.resolve():
        return target
    if target.exists():
        # If already exists (previous run), remove source to avoid duplicates
        try:
            original_pdf.unlink()
        except Exception:
            pass
        return target
    shutil.move(str(original_pdf), str(target))
    return target


def move_to_failed_dir(config: Config, original_pdf: Path) -> Path:
    target = config.failed / original_pdf.name
    config.failed.mkdir(parents=True, exist_ok=True)
    if original_pdf.resolve() == target.resolve():
        return target
    if target.exists():
        try:
            original_pdf.unlink()
        except Exception:
            pass
        return target
    shutil.move(str(original_pdf), str(target))
    return target


def find_pdf_files(config: Config) -> List[Path]:
    return sorted([p for p in config.inbox.glob("*.pdf") if p.is_file()])


def process_inbox_files(config: Config) -> None:
    validate_dependencies(config)

    config.inbox.mkdir(parents=True, exist_ok=True)
    config.processed.mkdir(parents=True, exist_ok=True)
    config.failed.mkdir(parents=True, exist_ok=True)
    config.logs_dir.mkdir(parents=True, exist_ok=True)

    pdfs = find_pdf_files(config)
    if not pdfs:
        print(f"No PDFs found in {config.inbox}")
        return

    for pdf in pdfs:
        try:
            convert_pdf_to_markdown(config, pdf)
            # Move only after full success
            moved = move_to_processed_dir(config, pdf)
            log_message(config, f"MOVED {pdf} -> {moved}")
        except Exception as e:
            log_message(config, f"ERROR {pdf} {type(e).__name__}: {e}")
            try:
                moved = move_to_failed_dir(config, pdf)
                log_message(config, f"MOVED {pdf} -> {moved}")
            except Exception:
                pass
            print(f"Error processing {pdf}: {e}", file=sys.stderr)


# -----------------------------
# CLI
# -----------------------------

def parse_args(argv: Optional[List[str]] = None) -> Config:
    parser = argparse.ArgumentParser(description="Convert PDFs to Obsidian-friendly Markdown")
    parser.add_argument("--inbox", default="inbox", help="Input directory for PDFs")
    parser.add_argument("--processed", default="processed", help="Directory for processed outputs (PDF + Markdown)")
    parser.add_argument("--failed", default="failed", help="Directory for unprocessed/failed PDFs")
    parser.add_argument("--logs", default="logs", help="Directory for logs and state")
    parser.add_argument("--log", default=None, help="Log file path (default logs/run.log)")
    parser.add_argument("--dpi", type=int, default=300, help="Rasterization DPI")
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers (reserved for future use)")
    parser.add_argument("--gpu-preference", choices=["auto", "cpu", "cuda"], default="auto", help="GPU preference (CUDA only)")
    parser.add_argument("--resume", action="store_true", help="Resume and append missing pages if output exists")
    parser.add_argument("--language-detection-pages", type=int, default=1, help="Number of pages to probe for language detection")
    parser.add_argument("--image-only-action", choices=["skip", "note"], default="skip", help="How to handle image-only PDFs")
    parser.add_argument("--min-text-chars", type=int, default=50, help="Minimum text characters in probe to treat as text")
    parser.add_argument("--min-boxes", type=int, default=3, help="Minimum OCR boxes in probe to treat as text")
    parser.add_argument("--min-conf", type=float, default=0.35, help="Minimum average confidence in probe to treat as text")
    parser.add_argument("--engine", choices=["easyocr", "docling"], default="easyocr", help="Text extraction engine to use")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="mps", help="Processing device for Docling engine")
    parser.add_argument("--image-export-mode", choices=["placeholder", "referenced", "embedded"], default="placeholder", help="Image export mode for Docling engine")
    parser.add_argument("--table-extraction-mode", choices=["fast", "accurate"], default="accurate", help="Table extraction mode for Docling engine")
    parser.add_argument("--fix-markdown-lint", action="store_true", help="Apply markdown linting fixes (remove trailing punctuation from headings, fix spacing, etc.)")

    args = parser.parse_args(argv)

    logs_dir = Path(args.logs)
    log_file = Path(args.log) if args.log else logs_dir / "run.log"

    return Config(
        inbox=Path(args.inbox),
        processed=Path(args.processed),
        failed=Path(args.failed),
        logs_dir=logs_dir,
        log_file=log_file,
        state_file=logs_dir / "state.json",
        dpi=args.dpi,
        workers=max(1, args.workers),
        gpu_pref=args.gpu_preference,
        resume=bool(args.resume),
        probe_pages=max(1, args.language_detection_pages),
        image_only_action=args.image_only_action,
        min_text_chars=args.min_text_chars,
        min_boxes=args.min_boxes,
        min_conf=float(args.min_conf),
        engine=args.engine,
        docling_device=args.device,
        docling_image_mode=args.image_export_mode,
        docling_table_mode=args.table_extraction_mode,
        fix_markdown_lint=args.fix_markdown_lint,
    )


def main(argv: Optional[List[str]] = None) -> int:
    config = parse_args(argv)
    try:
        process_inbox_files(config)
        return 0
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
