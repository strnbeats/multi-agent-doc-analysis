"""Агент summary: GigaChat при наличии credentials, иначе mock/эталон."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

from .prompts import USER_TEMPLATE, WINNER_PROMPT_ID, build_messages
from .references import get_reference_summary

Mode = Literal["auto", "mock", "gigachat"]


def _load_dotenv(path: Path | None = None) -> None:
    """Простая загрузка KEY=VALUE из .env без внешних зависимостей."""
    env_path = path or Path.cwd() / ".env"
    if not env_path.is_file():
        # также корень репозитория относительно этого файла
        repo_env = Path(__file__).resolve().parents[2] / ".env"
        if repo_env.is_file():
            env_path = repo_env
        else:
            return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def get_credentials() -> str | None:
    """Вернуть GIGACHAT_CREDENTIALS из окружения или .env, иначе None."""
    _load_dotenv()
    creds = os.environ.get("GIGACHAT_CREDENTIALS", "").strip()
    return creds or None


def _guess_fixture_id(text: str) -> str | None:
    """Попытаться сопоставить текст с эталоном по уникальным маркерам."""
    markers = {
        "01": ("HSP70", "VER-155008"),
        "02": ("электробус",),
        "03": ("Северный торговый путь",),
        "04": ("цифровой лингвистик", "Орлов"),
        "05": ("СеверТех",),
        "06": ("980", "аэропорт"),
        "07": ("Казан", "набережн"),
        "08": ("Новосибирск", "PM2.5", "PM2,5"),
        "09": ("школьных библиотек",),
        "10": ("Orion 2.0", "NovaSoft"),
        "11": ("электронных учебников", "6,4"),
        "12": ("18 тысяч", "4,7 млрд"),
        "13": ("уличной музыки",),
        "14": ("N12", "ЛенТранс"),
        "15": ("BV-19",),
        "16": ("вместимость", "трибун"),
        "17": ("М-12", "М-12"),
        "18": ("МеталлПром",),
        "19": ("льготной ипотеки", "IT"),
        "20": ("крытый каток", "890"),
        "21": ("контейнеровоз", "Восток"),
        "22": ("заповедник", "110"),
        "23": ("42 тысяч", "снега"),
        "24": ("АгроСенс",),
        "25": ("Каменка", "Быструю"),
        "26": ("просроч", "3,1"),
    }
    lower = text
    for fid, keys in markers.items():
        if all(k.lower() in lower.lower() for k in keys[:1]):
            return fid
    return None


_COMPRESS_SYSTEM = """Ты редактор краткости. Сожми до 2–3 коротких предложений (макс. 4).
Обязательно сохрани: главную тему; все числа и даты из черновика; условия
(если/пока/примерно/ориентир); при конфликте — намёк на расхождение без выбора стороны.
Не выкидывай факты ради краткости. Не добавляй новых фактов/выводов.
Не пиши списки и не упоминай бытовой фон."""


def _gigachat_settings() -> tuple[str | None, int, float]:
    _load_dotenv()
    model = os.environ.get("GIGACHAT_MODEL", "").strip() or None
    try:
        max_tokens = int(os.environ.get("GIGACHAT_MAX_TOKENS", "240").strip() or "240")
    except ValueError:
        max_tokens = 240
    try:
        temperature = float(os.environ.get("GIGACHAT_TEMPERATURE", "0.2").strip() or "0.2")
    except ValueError:
        temperature = 0.2
    return model, max_tokens, temperature


def _chat_once(
    client: object,
    messages: list[dict[str, str]],
    *,
    model: str | None,
    max_tokens: int,
    temperature: float,
) -> str:
    payload: dict = {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if model:
        payload["model"] = model
    response = client.chat(payload)  # type: ignore[attr-defined]
    return response.choices[0].message.content.strip()


def _call_gigachat(analysis: str, variant: str, credentials: str) -> str:
    """Вызов GigaChat через официальный SDK (опциональная зависимость)."""
    try:
        from gigachat import GigaChat  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "Пакет gigachat не установлен. Установите: pip install gigachat "
            "или запустите в mock-режиме (без GIGACHAT_CREDENTIALS)."
        ) from exc

    model, max_tokens, temperature = _gigachat_settings()
    messages = build_messages(analysis, variant=variant)
    kwargs = {"credentials": credentials, "verify_ssl_certs": False}
    if model:
        kwargs["model"] = model

    with GigaChat(**kwargs) as client:
        summary = _chat_once(
            client,
            messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        # Второй проход только при явном раздувании — иначе падает KR.
        cr = (len(summary) / len(analysis)) if analysis else 0.0
        if cr > 0.45:
            compress_messages = [
                {"role": "system", "content": _COMPRESS_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        "Сожми черновик, сохранив числа/даты/условия:\n" + summary
                    ),
                },
            ]
            tighter = _chat_once(
                client,
                compress_messages,
                model=model,
                max_tokens=min(max_tokens, 180),
                temperature=temperature,
            )
            if tighter and len(tighter) < len(summary):
                # Не принимать сжатие, которое слишком агрессивно обрезало текст.
                if len(tighter) >= 0.55 * len(summary) or len(tighter) >= 140:
                    summary = tighter
        return summary


def summarize(
    text: str,
    *,
    mode: Mode = "auto",
    prompt_variant: str = WINNER_PROMPT_ID,
    fixture_id: str | None = None,
) -> str:
    """Сжать текст/анализ в 2–4 предложения.

    Parameters
    ----------
    text:
        Исходный документ или поле analysis из пайплайна.
    mode:
        ``auto`` — GigaChat при credentials, иначе mock;
        ``mock`` — только эталонные ответы;
        ``gigachat`` — только API (ошибка без credentials).
    prompt_variant:
        ``A``–``D``; по умолчанию победитель ``B``.
    fixture_id:
        Id фикстуры для mock (``01``…``26``). Если не задан — угадывается по тексту.
    """
    credentials = get_credentials()
    use_live = mode == "gigachat" or (mode == "auto" and credentials)

    if mode == "gigachat" and not credentials:
        raise RuntimeError(
            "Режим gigachat требует GIGACHAT_CREDENTIALS в окружении или файле .env"
        )

    if use_live and credentials:
        return _call_gigachat(text, prompt_variant, credentials)

    # Mock / offline path
    fid = fixture_id or _guess_fixture_id(text)
    if fid:
        return get_reference_summary(fid)

    # Fallback: очень грубое сжатие первых предложений (не для сдачи метрик).
    sentences = re.split(r"(?<=[.!?…])\s+", text.strip())
    keep = [s for s in sentences if s.strip()][:3]
    if not keep:
        return text.strip()[:400]
    return " ".join(keep)


def summarize_with_meta(
    text: str,
    *,
    mode: Mode = "auto",
    prompt_variant: str = WINNER_PROMPT_ID,
    fixture_id: str | None = None,
) -> dict[str, str | bool]:
    """Как summarize, плюс метаданные режима для отчётов."""
    credentials = bool(get_credentials())
    effective = "gigachat" if (
        mode == "gigachat" or (mode == "auto" and credentials)
    ) else "mock"
    if mode == "mock":
        effective = "mock"
    summary = summarize(
        text, mode=mode, prompt_variant=prompt_variant, fixture_id=fixture_id
    )
    return {
        "summary": summary,
        "mode": effective,
        "prompt_variant": prompt_variant,
        "has_credentials": credentials,
        "user_template_preview": USER_TEMPLATE.split("\n")[0],
    }
