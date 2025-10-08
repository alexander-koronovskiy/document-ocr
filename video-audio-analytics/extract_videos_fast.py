





#!/usr/bin/env python3
"""
Быстрая детальная обработка видеоархива с построчным выводом
"""

import os
import re
import sys
from pathlib import Path
from typing import Iterable, List, Tuple
import json
import hashlib
from datetime import datetime
import time

def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def is_question_or_task(line: str) -> bool:
    if not line:
        return False
    lower = line.lower().strip()
    
    # Русские и английские префиксы для детекции вопросов/заданий
    question_prefixes = (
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
    
    # startswith any prefix
    if any(lower.startswith(p) for p in question_prefixes):
        return True
    # contains question mark
    if "?" in line:
        return True
    return False

def transcribe_video_simple(path: Path) -> str:
    """Простая транскрипция видео"""
    try:
        from faster_whisper import WhisperModel
    except Exception:
        print(f"⚠️ faster_whisper не установлен, пропускаем {path.name}")
        return ""
    
    try:
        # Используем самую быструю модель
        model = WhisperModel("tiny", device="cpu", compute_type="int8")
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
        return " ".join(parts)
    except Exception as e:
        print(f"❌ Ошибка при транскрипции {path.name}: {e}")
        return ""

def iter_video_files(root: Path) -> Iterable[Path]:
    exts = {".mp4", ".mkv", ".mov", ".avi"}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            yield p

def process_videos_batch(batch_size: int = 5) -> None:
    """Обрабатывает видео пакетами"""
    ROOT = Path(r"d:/CV")
    SRC = ROOT / "0_MATERIALS"
    OUT = ROOT / "materials.txt"
    
    if not SRC.exists():
        print(f"❌ Папка не найдена: {SRC}")
        return
    
    # Получаем все видеофайлы
    all_videos = list(iter_video_files(SRC))
    total = len(all_videos)
    
    if total == 0:
        print("📁 Видеофайлы не найдены!")
        return
    
    print(f"🎬 Найдено {total} видеофайлов")
    print(f"📦 Будем обрабатывать пакетами по {batch_size} файлов")
    print(f"📄 Результаты: {OUT}")
    print("=" * 60)
    
    # Очищаем файл результатов
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write(f"# Детальная обработка видеоархива\n")
        f.write(f"# Начало: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# Всего файлов: {total}\n")
        f.write("=" * 60 + "\n\n")
    
    processed = 0
    total_questions = 0
    
    # Обрабатываем пакетами
    for i in range(0, total, batch_size):
        batch = all_videos[i:i + batch_size]
        batch_num = i // batch_size + 1
        total_batches = (total + batch_size - 1) // batch_size
        
        print(f"\n📦 ПАКЕТ {batch_num}/{total_batches} ({len(batch)} файлов)")
        print("-" * 40)
        
        for vid_path in batch:
            print(f"🎬 Обрабатываем: {vid_path.name}")
            start_time = time.time()
            
            # Транскрибируем видео
            txt = transcribe_video_simple(vid_path)
            
            if txt:
                print(f"📝 Получен текст: {len(txt)} символов")
                
                # Ищем вопросы
                questions = []
                sentences = re.split(r"(?<=[.!?])\s+", txt)
                
                for raw in sentences:
                    line = normalize_text(raw)
                    if is_question_or_task(line):
                        questions.append(line)
                
                print(f"❓ Найдено вопросов: {len(questions)}")
                
                # Записываем в файл
                with open(OUT, 'a', encoding='utf-8') as f:
                    for question in questions:
                        f.write(f"[{vid_path.name}] {question}\n")
                        print(f"  ❓ {question[:80]}...")
                
                total_questions += len(questions)
            else:
                print(f"⚠️ Не удалось получить текст")
            
            processed += 1
            elapsed = time.time() - start_time
            
            # Прогресс
            pct = int(processed * 100 / total)
            print(f"⏱️ Время: {elapsed:.1f}с | Прогресс: {processed}/{total} ({pct}%)")
            print("-" * 40)
    
    # Финальная статистика
    print("\n" + "=" * 60)
    print("🎉 ОБРАБОТКА ЗАВЕРШЕНА!")
    print(f"📊 Обработано видео: {processed}/{total}")
    print(f"❓ Всего найдено вопросов: {total_questions}")
    print(f"📄 Результаты сохранены в: {OUT}")
    print("=" * 60)

def main():
    print("🚀 Запуск детальной обработки видеоархива")
    print("Выберите режим:")
    print("1. Обработать первые 5 видео (быстрый тест)")
    print("2. Обработать все видео пакетами по 5")
    print("3. Обработать все видео пакетами по 10")
    
    try:
        choice = input("Введите номер (1-3): ").strip()
        
        if choice == "1":
            print("🧪 Тестовый режим: первые 5 видео")
            # Ограничиваем до 5 файлов для теста
            ROOT = Path(r"d:/CV")
            SRC = ROOT / "0_MATERIALS"
            all_videos = list(iter_video_files(SRC))[:5]
            
            # Временно заменяем функцию
            global iter_video_files
            def iter_video_files_test(root):
                for vid in all_videos:
                    yield vid
            
            iter_video_files = iter_video_files_test
            process_videos_batch(5)
            
        elif choice == "2":
            print("📦 Режим: пакеты по 5 видео")
            process_videos_batch(5)
            
        elif choice == "3":
            print("📦 Режим: пакеты по 10 видео")
            process_videos_batch(10)
            
        else:
            print("❌ Неверный выбор, используем режим по умолчанию")
            process_videos_batch(5)
            
    except KeyboardInterrupt:
        print("\n⏹️ Обработка прервана пользователем")
    except Exception as e:
        print(f"❌ Ошибка: {e}")

if __name__ == "__main__":
    main()
