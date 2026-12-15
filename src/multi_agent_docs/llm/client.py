import logging
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from functools import lru_cache
from time import sleep, time
from threading import Lock
from typing import Protocol

import httpx
from gigachat import GigaChat
from gigachat.exceptions import ResponseError
from gigachat.models import Chat, Messages, MessagesRole

from ..config import Settings
from ..errors import LLMError
from ..models import LLMAnswer, TokenCount, TokenUsage


logger = logging.getLogger(__name__)


class LLMClient(Protocol):
    def ask(self, prompt: str, *, system_prompt: str = "") -> LLMAnswer:
        """Отправить данные отдельно от необязательных системных инструкций."""
        ...

    def count_tokens(self, text: str) -> int:
        """Посчитать токены в реализации языковой модели."""
        ...


def _retry_delay(error, attempt):
    cause = error.__cause__ if isinstance(error, LLMError) else error
    response = getattr(cause, "response", cause)
    status = getattr(response, "status_code", None)
    if status not in {408, 429, 500, 502, 503, 504} and not isinstance(
        cause, (TimeoutError, ConnectionError, httpx.TimeoutException,
                httpx.NetworkError, httpx.RemoteProtocolError)
    ):
        return None

    headers = getattr(response, "headers", None) or {}
    after = headers.get("retry-after") or headers.get("Retry-After")
    delay = 0.25 * 2**attempt
    if after:
        try:
            delay = max(delay, float(after))
        except ValueError:
            try:
                delay = max(delay, parsedate_to_datetime(after).timestamp() - time())
            except (TypeError, ValueError, OverflowError):
                return delay
    return min(delay, 5.0)


class TransientLLMError(LLMError):
    """Временный сбой после исчерпания технических повторов."""


@dataclass
class ToolTurn:
    """Ответ SDK с историей вызова, включая functions_state_id."""
    message: Messages
    usage: TokenCount


class RetryingLLM:
    """Повторять только один запрос, не перезапуская узел или исправление JSON."""

    def __init__(self, client: LLMClient):
        self.client = client
        self.retries = 0
        # Резервный счётчик на случай ошибки необязательного этапа.
        self.received = None

    def _call(self, operation, *args, **kwargs):
        usage = TokenUsage()
        for attempt in range(3):
            try:
                answer = operation(*args, **kwargs)
            except (LLMError, TimeoutError, ConnectionError, httpx.HTTPError, ResponseError) as error:
                delay = _retry_delay(error, attempt)
                if delay is not None and attempt == 2:
                    raise TransientLLMError() from error
                if delay is None:
                    if isinstance(error, LLMError):
                        raise
                    raise LLMError() from error
            else:
                if isinstance(answer, int):
                    return answer
                usage.add("request", answer.usage)
                if self.received is not None:
                    self.received.add("request", answer.usage)
                if isinstance(answer, ToolTurn):
                    if answer.message.function_call or answer.message.content.strip():
                        return ToolTurn(answer.message, usage.by_agent["request"])
                elif answer.content.strip():
                    return LLMAnswer(content=answer.content, usage=usage.by_agent["request"])
                if attempt == 2:
                    raise TransientLLMError("Модель вернула пустой ответ")
                delay = 0.25 * 2**attempt

            self.retries += 1
            logger.warning("Повтор запроса %d/2 через %.2f с", attempt + 1, delay)
            sleep(delay)

    def ask(self, prompt: str, *, system_prompt: str = "") -> LLMAnswer:
        return self._call(self.client.ask, prompt, system_prompt=system_prompt)

    def count_tokens(self, text: str) -> int:
        return self._call(self.client.count_tokens, text)

    def tool_turn(self, request: Chat) -> ToolTurn:
        """Повторять только текущий шаг диалога с инструментом."""
        return self._call(self.client.tool_turn, request)


class GigaChatClient:
    def tool_turn(self, request: Chat) -> ToolTurn:
        """Сохранить сообщение целиком для продолжения диалога с функцией."""
        try:
            with self._request_lock:
                response = self._client.chat(request)
            return ToolTurn(response.choices[0].message, TokenCount(
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens,
            ))
        except Exception as error:
            raise LLMError() from error

    def __init__(self, settings: Settings):
        # Один сеанс SDK обслуживает несколько обработчиков фрагментов.
        self._request_lock = Lock()
        self.model = settings.gigachat_model
        try:
            self._client = GigaChat(
                credentials=settings.gigachat_credentials,
                scope=settings.gigachat_scope,
                max_retries=0,
                model=settings.gigachat_model,
                verify_ssl_certs=settings.gigachat_verify_ssl,
                ca_bundle_file=(
                    str(settings.gigachat_ca_bundle_file)
                    if settings.gigachat_ca_bundle_file
                    else None
                ),
            )
        except Exception as error:
            raise LLMError("Не удалось настроить подключение к GigaChat") from error

    def ask(self, prompt: str, *, system_prompt: str = "") -> LLMAnswer:
        try:
            messages = []
            if system_prompt:
                messages.append(Messages(role=MessagesRole.SYSTEM, content=system_prompt))
            messages.append(Messages(role=MessagesRole.USER, content=prompt))
            with self._request_lock:
                response = self._client.chat(Chat(messages=messages))
            return LLMAnswer(
                content=(response.choices[0].message.content or "") if response.choices else "",
                usage=TokenCount(
                    input_tokens=response.usage.prompt_tokens,
                    output_tokens=response.usage.completion_tokens,
                    total_tokens=response.usage.total_tokens,
                ),
            )
        except Exception as error:
            raise LLMError() from error

    def count_tokens(self, text: str) -> int:
        try:
            with self._request_lock:
                result = self._client.tokens_count([text], model=self.model)
            return result[0].tokens
        except Exception as error:
            raise LLMError("Не удалось определить размер документа") from error


@lru_cache(maxsize=1)
def get_default_client() -> GigaChatClient:
    return GigaChatClient(Settings.from_env())
