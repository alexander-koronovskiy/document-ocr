#!/usr/bin/env python3
"""
Извлечение текста по ссылкам Telegram из раздела TG файла videoanalysis в tg_materials.

Стратегия получения контента:
- Пытаемся открыть t.me напрямую через requests с десктопным User-Agent
- Если страница недоступна (403/блок), пробуем веб-зеркала/прокси: https://r.jina.ai/http:// (reader proxy)

Выходной формат tg_materials:
  [N] TITLE or URL
  URL: <original>
  ---
  <plain text>
  ===
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import List, Tuple

import requests
from bs4 import BeautifulSoup  # pip install beautifulsoup4

ROOT = Path(r"d:/CV")
SRC = ROOT / "videoanalysis"
OUT = ROOT / "tg_materials"

TG_HEADER_RE = re.compile(r"^TG\s*$", re.IGNORECASE)
TG_LINK_RE = re.compile(r"https?://t\.me/[^\s)]+", re.IGNORECASE)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


def read_tg_links_from_videoanalysis(path: Path) -> List[str]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = [ln.strip() for ln in text.splitlines()]

    # Найти строку с "TG"
    try:
        idx = next(i for i, ln in enumerate(lines) if TG_HEADER_RE.match(ln))
    except StopIteration:
        return []

    # Собираем все ссылки t.me до конца файла
    links: List[str] = []
    for ln in lines[idx + 1 : ]:
        m = TG_LINK_RE.search(ln)
        if m:
            links.append(m.group(0))
    # dedup, preserve order
    seen = set()
    ordered: List[str] = []
    for u in links:
        if u not in seen:
            seen.add(u)
            ordered.append(u)
    return ordered


def fetch_direct(url: str) -> tuple[int, str]:
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        return r.status_code, r.text
    except Exception:
        return 0, ""


def fetch_via_reader(url: str) -> tuple[int, str]:
    # r.jina.ai acts as a plain-text readable proxy for HTTP URLs
    proxy = f"https://r.jina.ai/http://{url.replace('https://', '').replace('http://', '')}"
    try:
        r = requests.get(proxy, headers=HEADERS, timeout=25)
        return r.status_code, r.text
    except Exception:
        return 0, ""


def extract_text(html: str) -> tuple[str, str]:
    """Возвращает (title, plain_text). Пытается распарсить обычную страницу."""
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.title.text if soup.title else "").strip()
    # Пробуем вытащить основной контент
    # На t.me обычно контент в meta/og:description либо внутри body
    description = ""
    og = soup.find("meta", attrs={"property": "og:description"})
    if og and og.get("content"):
        description = og["content"].strip()

    # Фоллбек — извлечь видимый текст
    for tag in soup(["script", "style", "noscript"]):
        tag.extract()
    body_text = soup.get_text("\n")
    body_text = re.sub(r"\n{2,}", "\n\n", body_text)

    plain = description or body_text
    plain = plain.strip()
    return title, plain


def get_tg_content(url: str) -> Tuple[str, str]:
    # Попытка напрямую
    status, html = fetch_direct(url)
    if status == 200 and html:
        title, text = extract_text(html)
        if text:
            return title, text

    # Фоллбек — reader proxy
    status, text = fetch_via_reader(url)
    if status == 200 and text:
        # r.jina.ai возвращает уже очищенный текст
        title = url
        return title, text.strip()

    return "", ""


def write_header(out: Path, total: int) -> None:
    with out.open("w", encoding="utf-8") as f:
        f.write("TG\n\n")
        f.write(f"# Ссылок: {total}\n\n")


def append_item(out: Path, idx: int, url: str, title: str, text: str) -> None:
    with out.open("a", encoding="utf-8") as f:
        shown = title or url
        f.write(f"[{idx}] {shown}\n")
        f.write(f"URL: {url}\n")
        f.write("---\n")
        if text:
            f.write(text)
            if not text.endswith("\n"):
                f.write("\n")
        else:
            f.write("(no content)\n")
        f.write("===\n\n")


def main() -> None:
    links = read_tg_links_from_videoanalysis(SRC)
    total = len(links)
    write_header(OUT, total)
    for i, url in enumerate(links,  start=1):
        title, text = get_tg_content(url)
        append_item(OUT, i, url, title, text)
        # небольшой джиттер, чтобы не спамить
        time.sleep(0.5)


if __name__ == "__main__":
    main()


