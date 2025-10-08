import os
import re
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps
import subprocess


def _tesseract_cmd_candidates(path: Path) -> list:
    return [
        "tesseract",
        r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe",
        r"C:\\Program Files (x86)\\Tesseract-OCR\\tesseract.exe",
        r"D:\\Program Files\\Tesseract-OCR\\tesseract.exe",
    ]


ROOT = Path(r"d:/CV")
SRC = ROOT / "0_MATERIALS"
OUT = ROOT / "materials.txt"


# Русские и английские префиксы для детекции вопросов/заданий
QUESTION_PREFIXES: Tuple[str, ...] = (
    # RU questions
    "что", "как", "почему", "зачем", "где", "когда",
    "какие", "какой", "какая", "каков", "сколько",
    # RU tasks/imperative
    "опишите", "объясните", "поясните", "расскажите", "спроектируйте",
    "разработайте", "докажите", "решите", "напишите", "реализуйте",
    "найдите", "оцените",
    # EN
    "explain", "how", "why", "what", "when", "where", "which",
    "design", "implement", "prove",
)


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_question_or_task(line: str) -> bool:
    if not line:
        return False
    lower = line.lower().strip()
    # startswith any prefix
    if any(lower.startswith(p) for p in QUESTION_PREFIXES):
        return True
    # contains question mark
    if "?" in line:
        return True
    return False


def preprocess_image_for_ocr_pil(pil_img: Image.Image) -> Image.Image:
    # Convert to grayscale and increase contrast
    img = ImageOps.grayscale(pil_img)
    img = ImageOps.autocontrast(img)
    # Simple binarization (threshold)
    try:
        arr = np.array(img)
        _, th = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return Image.fromarray(th)
    except Exception:
        return img


def ocr_image(path: Path) -> str:
    # Read via PIL to better handle non-ASCII paths
    try:
        pil_src = Image.open(str(path))
    except Exception:
        return ""
    pil = preprocess_image_for_ocr_pil(pil_src)
    # Используем системный tesseract через CLI, чтобы избежать Python-зависимостей
    # Команда: tesseract <input> stdout -l rus+eng
    for cmd in _tesseract_cmd_candidates(path):
        try:
            # Write temp PNG to pass preprocessed image to tesseract
            tmp_png = path.with_suffix('.ocr_tmp.png')
            try:
                pil.save(tmp_png)
            except Exception:
                continue
            result = subprocess.run(
                [cmd, str(tmp_png), "stdout", "-l", "rus+eng"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=False,
                encoding="utf-8",
            )
            try:
                tmp_png.unlink(missing_ok=True)
            except Exception:
                pass
            if result.returncode == 0 and result.stdout:
                return result.stdout
        except Exception:
            continue
    return ""


def iter_image_files(root: Path) -> Iterable[Path]:
    exts = {".jpg", ".jpeg", ".png"}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def iter_video_files(root: Path) -> Iterable[Path]:
    exts = {".mp4", ".mkv", ".mov", ".avi"}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def transcribe_video(path: Path) -> str:
    # Use faster-whisper (no numba) to avoid NumPy/Numba conflicts
    try:
        from faster_whisper import WhisperModel
    except Exception:
        return ""
    try:
        model = WhisperModel("large-v3", device="cpu", compute_type="int8")
        segments, info = model.transcribe(str(path), language="ru")
        parts = []
        for seg in segments:
            if hasattr(seg, "text") and seg.text:
                parts.append(seg.text)
        return " ".join(parts)
    except Exception:
        return ""


def append_questions(out_path: Path, items: List[Tuple[str, str]]) -> None:
    if not items:
        return
    # de-duplicate by normalized lowercased question text
    seen = set()
    lines: List[str] = []
    for src, q in items:
        key = normalize_text(q).lower()
        if not key:
            continue
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"[{src}] {normalize_text(q)}\n")
    if not lines:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        f.writelines(lines)


def process_images() -> None:
    image_files = list(iter_image_files(SRC))
    total = len(image_files)
    if total == 0:
        return
    collected: List[Tuple[str, str]] = []
    for idx, img_path in enumerate(image_files, start=1):
        txt = ocr_image(img_path)
        for raw in txt.splitlines():
            line = normalize_text(raw)
            if is_question_or_task(line):
                collected.append((img_path.name, line))
        # периодически сбрасываем результаты, чтобы не держать все в памяти
        if len(collected) >= 100:
            append_questions(OUT, collected)
            collected.clear()
        # прогресс‑бар
        pct = int(idx * 100 / total)
        bar_len = 30
        filled = int(bar_len * pct / 100)
        bar = "#" * filled + "-" * (bar_len - filled)
        print(f"[IMAGES] |{bar}| {pct:3d}%  {idx}/{total}  {img_path.name}", flush=True)
    append_questions(OUT, collected)


def process_videos() -> None:
    video_files = list(iter_video_files(SRC))
    total = len(video_files)
    if total == 0:
        return
    for idx, vid_path in enumerate(video_files, start=1):
        txt = transcribe_video(vid_path)
        collected: List[Tuple[str, str]] = []
        if txt:
            # split on sentence boundaries; rough heuristic
            for raw in re.split(r"(?<=[.!?])\s+", txt):
                line = normalize_text(raw)
                if is_question_or_task(line):
                    collected.append((vid_path.name, line))
        append_questions(OUT, collected)
        # прогресс‑бар
        pct = int(idx * 100 / total)
        bar_len = 30
        filled = int(bar_len * pct / 100)
        bar = "#" * filled + "-" * (bar_len - filled)
        print(f"[VIDEOS] |{bar}| {pct:3d}%  {idx}/{total}  {vid_path.name}", flush=True)


def main() -> None:
    if not SRC.exists():
        print(f"Source not found: {SRC}", file=sys.stderr)
        sys.exit(1)
    # images first (fast), then videos (slow)
    process_images()
    process_videos()


if __name__ == "__main__":
    main()


