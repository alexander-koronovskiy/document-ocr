#!/usr/bin/env python3
"""
Детальная обработка всего архива видеозаписей с построчным выводом в materials.txt
"""

import os
import re
import sys
from pathlib import Path
from typing import Iterable, List, Tuple
import concurrent.futures
import hashlib
import json
from functools import lru_cache
from datetime import datetime
import time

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
CACHE_FILE = ROOT / "video_cache.json"
PROCESSED_FILE = ROOT / "video_processed.json"

# Кэш для результатов обработки видео
video_cache = {}
processed_videos = set()

# В этой версии мы НЕ фильтруем по типам фраз — пишем весь текст

def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def is_nonempty(line: str) -> bool:
    return bool(line and line.strip())

def get_file_hash(path: Path) -> str:
    """Получает хэш файла для кэширования"""
    try:
        with open(path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    except Exception:
        return ""

def load_cache():
    """Загружает кэш из файла"""
    global video_cache, processed_videos
    
    # Загружаем кэш видео
    if CACHE_FILE.exists():
        try:
            with open(CACHE_FILE, 'r', encoding='utf-8') as f:
                video_cache = json.load(f)
        except Exception:
            video_cache = {}
    
    # Загружаем список обработанных видео
    if PROCESSED_FILE.exists():
        try:
            with open(PROCESSED_FILE, 'r', encoding='utf-8') as f:
                processed_videos = set(json.load(f))
        except Exception:
            processed_videos = set()

def save_cache():
    """Сохраняет кэш в файл"""
    try:
        with open(CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(video_cache, f, ensure_ascii=False, indent=2)
    except Exception:
        pass
    
    try:
        with open(PROCESSED_FILE, 'w', encoding='utf-8') as f:
            json.dump(list(processed_videos), f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def is_already_processed(file_path: Path) -> bool:
    """Проверяет, был ли файл уже обработан"""
    return file_path.name in processed_videos

def transcribe_video(path: Path) -> str:
    """Транскрибирует видео с оптимизированными настройками"""
    # Проверяем кэш
    file_hash = get_file_hash(path)
    if file_hash and file_hash in video_cache:
        return video_cache[file_hash]
    
    # Use faster-whisper с оптимизированными настройками
    try:
        from faster_whisper import WhisperModel
    except Exception:
        return ""
    
    try:
        # Используем более быструю модель и настройки
        model = WhisperModel("base", device="cpu", compute_type="int8")
        segments, info = model.transcribe(
            str(path), 
            language="ru",
            beam_size=1,  # Уменьшаем beam_size для скорости
            best_of=1,    # Уменьшаем best_of для скорости
            temperature=0.0,  # Детерминированный результат
            condition_on_previous_text=False  # Не учитываем предыдущий текст
        )
        parts = []
        for seg in segments:
            if hasattr(seg, "text") and seg.text:
                parts.append(seg.text)
        
        result_text = " ".join(parts)
        
        # Сохраняем в кэш
        if file_hash and result_text:
            video_cache[file_hash] = result_text
        
        return result_text
    except Exception as e:
        print(f"Ошибка при транскрипции {path.name}: {e}")
        return ""

def iter_video_files(root: Path) -> Iterable[Path]:
    exts = {".mp4", ".mkv", ".mov", ".avi"}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            yield p

def append_transcript(out_path: Path, items: List[Tuple[str, str]]) -> None:
    """Добавляет ПОЛНУЮ транскрипцию построчно без дедупликации"""
    if not items:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        for src, text in items:
            line = normalize_text(text)
            if not is_nonempty(line):
                continue
            f.write(f"[{src}] {line}\n")
        f.flush()

def process_single_video(vid_path: Path) -> List[Tuple[str, str]]:
    """Обрабатывает одно видео с детальным выводом"""
    if is_already_processed(vid_path):
        return []
    
    print(f"🎬 Начинаем обработку: {vid_path.name}")
    start_time = time.time()
    
    collected: List[Tuple[str, str]] = []
    txt = transcribe_video(vid_path)
    
    if txt:
        print(f"📝 Получен текст из {vid_path.name}: {len(txt)} символов")
        
        # Разбиваем на предложения и сохраняем ВСЁ без фильтрации
        sentences = re.split(r"(?<=[.!?])\s+", txt)
        print(f"📄 Разбито на {len(sentences)} предложений")
        for raw in sentences:
            line = normalize_text(raw)
            if is_nonempty(line):
                collected.append((vid_path.name, line))
        print(f"✅ Строк к записи из {vid_path.name}: {len(collected)}")
    else:
        print(f"⚠️ Не удалось получить текст из {vid_path.name}")
    
    # Отмечаем файл как обработанный
    processed_videos.add(vid_path.name)
    
    elapsed = time.time() - start_time
    print(f"⏱️ Время обработки {vid_path.name}: {elapsed:.1f} сек")
    
    return collected

def process_videos_detailed() -> None:
    """Детальная обработка всех видеофайлов"""
    video_files = [f for f in iter_video_files(SRC) if not is_already_processed(f)]
    total = len(video_files)
    
    if total == 0:
        print("🎉 Все видео уже обработаны!")
        return
    
    print(f"🚀 Начинаем детальную обработку {total} видеофайлов...")
    print(f"📁 Папка: {SRC}")
    print(f"📄 Результат: {OUT}")
    print("=" * 60)
    
    # Очищаем файл результатов
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write(f"# Детальная обработка видеоархива\n")
        f.write(f"# Начало: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# Всего файлов: {total}\n")
        f.write("=" * 60 + "\n\n")
    
    # Используем ProcessPoolExecutor для видео (CPU-intensive)
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as executor:
        # Запускаем задачи
        future_to_path = {executor.submit(process_single_video, vid_path): vid_path 
                         for vid_path in video_files}
        
        completed = 0
        total_questions = 0
        
        for future in concurrent.futures.as_completed(future_to_path):
            vid_path = future_to_path[future]
            try:
                result = future.result()
                append_transcript(OUT, result)
                total_questions += len(result)
                completed += 1
                
                # Детальный прогресс-бар
                pct = int(completed * 100 / total)
                bar_len = 50
                filled = int(bar_len * pct / 100)
                bar = "█" * filled + "░" * (bar_len - filled)
                
                print(f"\n📊 ПРОГРЕСС: |{bar}| {pct:3d}%  {completed}/{total}")
                print(f"📈 Обработано: {completed}/{total} видео")
                print(f"❓ Найдено вопросов: {total_questions}")
                print(f"📁 Текущий файл: {vid_path.name}")
                print("-" * 60)
                
            except Exception as e:
                print(f"❌ Ошибка при обработке {vid_path}: {e}")
                completed += 1
    
    # Финальная статистика
    print("\n" + "=" * 60)
    print("🎉 ОБРАБОТКА ЗАВЕРШЕНА!")
    print(f"📊 Обработано видео: {completed}/{total}")
    print(f"❓ Всего найдено вопросов: {total_questions}")
    print(f"📄 Результаты сохранены в: {OUT}")
    print(f"💾 Кэш сохранен в: {CACHE_FILE}")
    print("=" * 60)

def main() -> None:
    if not SRC.exists():
        print(f"❌ Папка не найдена: {SRC}")
        sys.exit(1)
    
    print("🔄 Загружаем кэш...")
    load_cache()
    
    try:
        print("🎬 Начинаем детальную обработку видеоархива...")
        process_videos_detailed()
        
    finally:
        print("💾 Сохраняем кэш...")
        save_cache()
    
    print("✅ Программа завершена!")

if __name__ == "__main__":
    main()
