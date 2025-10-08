#!/usr/bin/env python3
"""
Транскрибация аудиофайлов из папки youtube_audio в файл audio_materials.
Поддерживает различные аудиоформаты: .webm, .mp3, .wav, .m4a, .aac, .ogg
"""

import os
import re
import sys
import json
import hashlib
import time
from pathlib import Path
from typing import List, Dict, Tuple
from datetime import datetime
import concurrent.futures

# Параметры путей
ROOT = Path(r"d:/CV")
AUDIO_SRC = ROOT / "0_MATERIALS" / "youtube_audio"
OUTPUT_FILE = ROOT / "audio_materials"
CACHE_FILE = ROOT / "audio_cache.json"

# Поддерживаемые аудиоформаты
AUDIO_EXTENSIONS = {".webm", ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".opus"}

# Кэш для результатов транскрибации
audio_cache = {}
processed_files = set()


def normalize_text(text: str) -> str:
    """Нормализует текст транскрибации"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_file_hash(path: Path) -> str:
    """Получает хэш файла для кэширования"""
    try:
        with open(path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    except Exception:
        return ""


def load_cache():
    """Загружает кэш из файла"""
    global audio_cache, processed_files
    
    if CACHE_FILE.exists():
        try:
            with open(CACHE_FILE, 'r', encoding='utf-8') as f:
                cache_data = json.load(f)
                audio_cache = cache_data.get('transcriptions', {})
                processed_files = set(cache_data.get('processed_files', []))
        except Exception:
            audio_cache = {}
            processed_files = set()


def save_cache():
    """Сохраняет кэш в файл"""
    try:
        cache_data = {
            'transcriptions': audio_cache,
            'processed_files': list(processed_files),
            'last_updated': datetime.now().isoformat()
        }
        with open(CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def is_already_processed(file_path: Path) -> bool:
    """Проверяет, был ли файл уже обработан"""
    return file_path.name in processed_files


def transcribe_audio_file(path: Path) -> str:
    """Транскрибирует аудиофайл с использованием faster-whisper"""
    # Проверяем кэш
    file_hash = get_file_hash(path)
    if file_hash and file_hash in audio_cache:
        return audio_cache[file_hash]
    
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print(f"[ERROR] faster_whisper не установлен. Установите: pip install faster-whisper")
        return ""
    
    try:
        # Используем быструю модель для аудио
        model = WhisperModel("base", device="cpu", compute_type="int8")
        segments, info = model.transcribe(
            str(path), 
            language="ru",
            beam_size=1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False
        )
        
        parts = []
        for seg in segments:
            if hasattr(seg, "text") and seg.text:
                parts.append(seg.text)
        
        result_text = " ".join(parts)
        
        # Сохраняем в кэш
        if file_hash and result_text:
            audio_cache[file_hash] = result_text
        
        return result_text
        
    except Exception as e:
        print(f"[ERROR] Ошибка при транскрипции {path.name}: {e}")
        return ""


def get_audio_files(root: Path) -> List[Path]:
    """Получает список всех аудиофайлов в папке"""
    audio_files = []
    for file_path in root.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in AUDIO_EXTENSIONS:
            audio_files.append(file_path)
    return sorted(audio_files)


def render_progress(current: int, total: int, width: int = 50) -> str:
    """Создает строку прогресс-бара"""
    if total <= 0:
        bar = "-" * width
        return f"[{bar}]   0%  0/0"
    
    pct = int(current * 100 / total)
    filled = int(width * current / total)
    bar = "#" * filled + "-" * (width - filled)
    return f"[{bar}] {pct:3d}%  {current}/{total}"


def process_single_audio(audio_path: Path) -> Tuple[str, str]:
    """Обрабатывает один аудиофайл"""
    if is_already_processed(audio_path):
        return audio_path.name, ""
    
    print(f"[AUDIO] Обрабатываем: {audio_path.name}")
    start_time = time.time()
    
    # Транскрибируем аудио
    transcript = transcribe_audio_file(audio_path)
    
    if transcript:
        # Разбиваем на предложения
        sentences = re.split(r"(?<=[.!?])\s+", transcript)
        processed_sentences = []
        
        for raw in sentences:
            line = normalize_text(raw)
            if line and len(line.strip()) > 10:  # Фильтруем слишком короткие фразы
                processed_sentences.append(line)
        
        result_text = "\n".join(processed_sentences)
        
        # Отмечаем файл как обработанный
        processed_files.add(audio_path.name)
        
        elapsed = time.time() - start_time
        print(f"[OK] {audio_path.name}: {len(result_text)} символов за {elapsed:.1f}с")
        
        return audio_path.name, result_text
    else:
        print(f"[WARN] Не удалось транскрибировать {audio_path.name}")
        return audio_path.name, ""


def write_transcript_to_file(filename: str, transcript: str) -> None:
    """Записывает транскрипт в файл"""
    if not transcript:
        return
    
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    # Если файл пустой, добавляем заголовок
    if not OUTPUT_FILE.exists() or OUTPUT_FILE.stat().st_size == 0:
        with OUTPUT_FILE.open("w", encoding="utf-8") as f:
            f.write("# Транскрибация аудиофайлов\n")
            f.write(f"# Начало обработки: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
    
    # Добавляем транскрипт
    with OUTPUT_FILE.open("a", encoding="utf-8") as f:
        f.write(f"\n[{filename}]\n")
        f.write("-" * 60 + "\n")
        f.write(transcript)
        f.write("\n\n")


def process_audio_files() -> None:
    """Основная функция обработки аудиофайлов"""
    if not AUDIO_SRC.exists():
        print(f"[ERROR] Папка не найдена: {AUDIO_SRC}")
        return
    
    audio_files = get_audio_files(AUDIO_SRC)
    total_files = len(audio_files)
    
    if total_files == 0:
        print("[INFO] Аудиофайлы не найдены!")
        return
    
    # Фильтруем уже обработанные файлы
    unprocessed_files = [f for f in audio_files if not is_already_processed(f)]
    unprocessed_count = len(unprocessed_files)
    
    print(f"[INFO] Найдено {total_files} аудиофайлов")
    print(f"[INFO] Уже обработано: {total_files - unprocessed_count}")
    print(f"[INFO] К обработке: {unprocessed_count}")
    print(f"[INFO] Результат: {OUTPUT_FILE}")
    print("=" * 80)
    
    if unprocessed_count == 0:
        print("[SUCCESS] Все аудиофайлы уже обработаны!")
        return
    
    # Обрабатываем файлы
    processed_count = 0
    total_transcript_length = 0
    
    # Используем ThreadPoolExecutor для аудио (I/O bound)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        # Запускаем задачи
        future_to_file = {executor.submit(process_single_audio, audio_file): audio_file 
                         for audio_file in unprocessed_files}
        
        for future in concurrent.futures.as_completed(future_to_file):
            audio_file = future_to_file[future]
            try:
                filename, transcript = future.result()
                write_transcript_to_file(filename, transcript)
                
                if transcript:
                    total_transcript_length += len(transcript)
                
                processed_count += 1
                
                # Показываем прогресс
                progress = render_progress(processed_count, unprocessed_count)
                print(f"\r[PROGRESS] {progress}", end="", flush=True)
                
            except Exception as e:
                print(f"\n[ERROR] Ошибка при обработке {audio_file.name}: {e}")
                processed_count += 1
    
    print(f"\n\n" + "=" * 80)
    print("[SUCCESS] ОБРАБОТКА ЗАВЕРШЕНА!")
    print(f"[INFO] Обработано файлов: {processed_count}/{unprocessed_count}")
    print(f"[INFO] Общий объем текста: {total_transcript_length:,} символов")
    print(f"[INFO] Результаты сохранены в: {OUTPUT_FILE}")
    print(f"[INFO] Кэш сохранен в: {CACHE_FILE}")
    print("=" * 80)


def main() -> None:
    """Главная функция"""
    print("[AUDIO] Запуск транскрибации аудиофайлов")
    print("=" * 80)
    
    # Загружаем кэш
    print("[INFO] Загружаем кэш...")
    load_cache()
    
    try:
        # Обрабатываем файлы
        process_audio_files()
        
    except KeyboardInterrupt:
        print("\n[STOP] Обработка прервана пользователем")
    except Exception as e:
        print(f"\n[ERROR] Критическая ошибка: {e}")
    finally:
        # Сохраняем кэш
        print("[INFO] Сохраняем кэш...")
        save_cache()
    
    print("[SUCCESS] Программа завершена!")


if __name__ == "__main__":
    main()
