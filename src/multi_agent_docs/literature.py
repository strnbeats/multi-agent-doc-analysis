"""Public scholarly metadata. Never follow URLs supplied by a document."""
from __future__ import annotations

import re
from threading import Lock
from time import monotonic, sleep
from urllib.parse import quote
from xml.etree import ElementTree as ET

import httpx

ID = r"\d{4}\.\d{4,5}(?:v[1-9]\d*)?"
REFERENCE = re.compile(rf"\barxiv(?:\s*:\s*|\.org/(?:abs|pdf)/)({ID})\b(?:\s*;\s*version\s+([1-9]\d*)\b)?", re.I)
_lock = Lock()
_next_request = 0.0


def reference_ids(text):
    ids = {}
    for match in REFERENCE.finditer(text):
        key = match[1].lower()
        if match[2] and "v" not in key:
            key += "v" + match[2]
        ids[key] = None
    return list(ids)


def _get(url, params):
    response = httpx.get(url, params=params, timeout=10,
                         headers={"User-Agent": "arXivarius/1.0 (scholarly metadata)"})
    response.raise_for_status()
    return response


def arxiv_records(ids):
    """Single batch, one concurrent request per process with a three-second pause."""
    global _next_request
    if not ids:
        return {}
    if len(ids) > 20 or not all(re.fullmatch(ID, key) for key in ids):
        raise ValueError("Invalid arXiv batch")
    try:
        with _lock:
            sleep(max(0, _next_request - monotonic()))
            try:
                response = _get("https://export.arxiv.org/api/query",
                                {"id_list": ",".join(ids), "max_results": len(ids)})
            finally:
                _next_request = monotonic() + 3
        root = ET.fromstring(response.content)
        records = {}
        for entry in root.findall("{*}entry"):
            version = (entry.findtext("{*}id") or "").rsplit("/", 1)[-1]
            title = " ".join((entry.findtext("{*}title") or "").split())
            author = (entry.findtext("{*}author/{*}name") or "").strip()
            if not title or not author or not re.fullmatch(ID, version):
                continue
            for key in (version, version.split("v")[0]):
                if key in ids:
                    records[key] = dict(title=title[:350], first_author=author[:120],
                                        url="https://arxiv.org/abs/" + version)
        return records
    except (httpx.HTTPError, ET.ParseError):
        return {}


def search(query):
    query = query.strip()
    if not 3 <= len(query) <= 200:
        return "Введите от 3 до 200 символов.", []
    key = re.fullmatch(rf"(?:arxiv:\s*)?({ID})", query, re.I)
    if key:
        rows = list(arxiv_records([key[1].lower()]).values())
        return ("arXiv" if rows else "Не удалось получить запись arXiv."), rows
    try:
        data = _get("https://api.crossref.org/works",
                    {"query.bibliographic": query, "rows": 5}).json()
        rows = []
        for work in data["message"]["items"][:5]:
            doi = work.get("DOI", "")
            if not doi.startswith("10.") or not work.get("title"):
                continue
            author = (work.get("author") or [{}])[0]
            rows.append(dict(title=work["title"][0][:350],
                             first_author=author.get("family") or author.get("name") or "—",
                             url="https://doi.org/" + quote(doi, safe="/")))
        return ("Crossref" if rows else "В Crossref ничего не найдено."), rows
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        return "Crossref недоступен. Повторите позже.", []
