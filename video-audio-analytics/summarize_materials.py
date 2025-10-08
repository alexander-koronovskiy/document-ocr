#!/usr/bin/env python3
"""
Краткое суммирование материалов из audio_materials, tg_materials, video_materials.txt
в materials_by_structure по уже существующим темам (заголовки '## ...').

Подход:
- Читаем текущие темы из materials_by_structure (если нет, используем дефолтные 11)
- Для каждой строки источников определяем тему по ключевым словам
- Аггрегируем короткие идеи (dedupe, тримминг) и вытаскиваем 3-7 примеров-цитат на тему
- Перезаписываем materials_by_structure краткими буллетами
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(r"d:/CV")
SRC_AUDIO = ROOT / "audio_materials"
SRC_TG = ROOT / "tg_materials"
SRC_VIDEO = ROOT / "video_materials.txt"
OUT = ROOT / "materials_by_structure"


def read_lines(path: Path, max_lines: int | None = None) -> List[str]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = [ln.strip() for ln in text.splitlines()]
    return lines if max_lines is None else lines[:max_lines]


def existing_topics(out_path: Path) -> List[str]:
    topics: List[str] = []
    if out_path.exists():
        for ln in read_lines(out_path):
            if ln.startswith("## "):
                topics.append(ln[3:].strip())
    if topics:
        return topics
    return [
        "ab testing",
        "metrics",
        "srm",
        "aa tests",
        "hypothesis",
        "platform",
        "design",
        "sql",
        "ml",
        "system design",
        "other",
    ]


TOPIC_KEYWORDS: Dict[str, List[str]] = {
    "ab testing": ["аб тест", "a/b", "эксперимент", "экспа", "p-value", "альфа", "mde", "конверси"],
    "metrics": ["метрик", "ctr", "arpu", "конверси", "bootstrap", "дельта-метод", "ratio"],
    "srm": ["srm", "дисбаланс", "хи2", "sample ratio"],
    "aa tests": ["аа тест", "aa тест"],
    "hypothesis": ["гипотез", "insight", "ретеншен", "cro", "валидир"],
    "platform": ["сплит", "платформ", "ортогональ", "sutva", "switchback", "cuped", "стратификац"],
    "design": ["воронк", "ui", "ux", "кнопк", "страниц", "оффер", "персонализац"],
    "sql": ["sql", "join", "индекс", "таблиц", "квер"],
    "ml": ["ml", "модель", "валидац", "feature", "регресс", "классифик"],
    "system design": ["кэш", "шард", "очеред", "масштаб", "latency", "throughput"],
}


def classify(line: str) -> str:
    low = line.lower()
    best_topic = "other"
    best_hits = 0
    for topic, keys in TOPIC_KEYWORDS.items():
        hits = sum(1 for k in keys if k in low)
        if hits > best_hits:
            best_hits = hits
            best_topic = topic
    if best_hits == 0:
        if "srm" in low:
            return "srm"
        if "aa тест" in low or "аа тест" in low:
            return "aa tests"
        if "гипотез" in low:
            return "hypothesis"
    return best_topic


def normalize_idea(text: str) -> str:
    # Убираем эмодзи/шумовые маркеры
    t = re.sub(r"^[\-\*\s•]+", "", text).strip()
    t = re.sub(r"\s+", " ", t)
    return t[:240]


def extract_key_ideas(lines: List[str]) -> List[str]:
    ideas: List[str] = []
    for ln in lines:
        if not ln:
            continue
        # Пропустим чистые служебные строки TG
        if ln.startswith("URL:") or ln in ("---", "==="):
            continue
        # Берём содержательные фразы/предложения
        if len(ln) >= 30 and any(x in ln.lower() for x in (
            "конверс", "метрик", "гипотез", "srm", "aa", "альф", "p-value", "сплит", "валид", "модель", "sql", "кнопк", "страниц"
        )):
            ideas.append(normalize_idea(ln))
    # dedupe сохраняя порядок
    seen = set()
    uniq: List[str] = []
    for it in ideas:
        if it not in seen:
            seen.add(it)
            uniq.append(it)
    return uniq


def summarize_bucket(items: List[str], max_bullets: int = 20, max_examples: int = 10) -> Tuple[List[str], List[str]]:
    # Идеи как короткие утверждения
    key_ideas = extract_key_ideas(items)[:max_bullets]
    # Примеры — берём первые встреченные содержательные строки
    examples: List[str] = []
    for ln in items:
        if len(examples) >= max_examples:
            break
        t = normalize_idea(ln)
        if len(t) > 40 and not t.lower().startswith("url:") and t not in key_ideas:
            examples.append(t)
    return key_ideas, examples


def main() -> None:
    topics = existing_topics(OUT)
    buckets: Dict[str, List[str]] = defaultdict(list)

    # Источники
    audio = read_lines(SRC_AUDIO)
    tg = read_lines(SRC_TG)
    video = read_lines(SRC_VIDEO)

    # Раскладываем по темам (с метками источника)
    for src_tag, src_lines in (("AUDIO", audio), ("TG", tg), ("VIDEO", video)):
        for ln in src_lines:
            if not ln.strip():
                continue
            topic = classify(ln)
            buckets[topic].append(f"[{src_tag}] {ln}")

    # Пишем краткие сводки
    with OUT.open("w", encoding="utf-8") as f:
        f.write("# Materials by structure (summary)\n\n")
        for topic in topics:
            items = buckets.get(topic, [])
            f.write(f"## {topic}\n\n")
            if not items:
                f.write("(нет материалов)\n\n")
                continue

            # Группируем по источнику
            src_groups = {"AUDIO": [], "TG": [], "VIDEO": []}
            for it in items:
                if it.startswith("[AUDIO]"):
                    src_groups["AUDIO"].append(it)
                elif it.startswith("[TG]"):
                    src_groups["TG"].append(it)
                else:
                    src_groups["VIDEO"].append(it)

            for src_name in ("AUDIO", "TG", "VIDEO"):
                group = src_groups[src_name]
                if not group:
                    continue
                f.write(f"### {src_name}\n")
                key_ideas, examples = summarize_bucket(group)
                if key_ideas:
                    f.write("- Идеи:\n")
                    for idea in key_ideas:
                        f.write(f"  - {idea}\n")
                if examples:
                    f.write("- Примеры:\n")
                    for ex in examples:
                        f.write(f"  - {ex}\n")
                f.write("\n")


if __name__ == "__main__":
    main()


