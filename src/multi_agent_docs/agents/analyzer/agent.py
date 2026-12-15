import json

from gigachat.models import Chat, Messages, MessagesRole

from ...errors import PipelineError
from ...llm.client import RetryingLLM
from .prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from .tools import VERIFY, QUOTES, invalid_quotes, verify_quotes


def extract(state):
    """Клиенты v1 без расширения продолжают работать через обычный ask."""
    prompt = USER_PROMPT_TEMPLATE.replace("{{DOCUMENT}}", state["text"])
    llm = state["llm"]
    client = llm.client if isinstance(llm, RetryingLLM) else llm
    usage = state["token_usage"]
    if callable(getattr(type(client), "tool_turn", None)):
        messages = [Messages(role=MessagesRole.SYSTEM, content=SYSTEM_PROMPT),
                    Messages(role=MessagesRole.USER, content=prompt)]
        turn = llm.tool_turn(Chat(messages=messages, functions=[VERIFY], function_call="auto"))
        usage.add("Analyzer", turn.usage)
        if turn.message.function_call:
            return dict(messages=messages + [turn.message], token_usage=usage)
        return dict(analysis=turn.message.content, token_usage=usage)
    answer = llm.ask(prompt, system_prompt=SYSTEM_PROMPT)
    usage.add("Analyzer", answer.usage)
    return dict(analysis=answer.content, token_usage=usage)


def execute_tool(state):
    """Разрешить только проверку цитат по исходнику из состояния."""
    messages = state["messages"]
    call = messages[-1].function_call
    if call.name != VERIFY.name:
        return {"messages": [], "errors": ["Недопустимый инструмент"]}
    result = verify_quotes(state["text"], (call.arguments or {}).get("quotes"))
    reply = Messages(role=MessagesRole.FUNCTION, name=VERIFY.name,
                     content=json.dumps(result, ensure_ascii=False))
    return {"messages": messages + [reply]}


def refine(state):
    """Один раз завершить вызов функции либо исправить ошибочные выдержки."""
    llm = state["llm"]
    if state.get("messages"):
        turn = llm.tool_turn(Chat(messages=state["messages"], functions=[VERIFY],
                                  function_call="none"))
        content, cost = turn.message.content, turn.usage
        if turn.message.function_call or not content.strip():
            raise PipelineError("Не удалось получить анализ после проверки цитат.")
    else:
        data = {"source": state["text"], "draft": state.get("analysis", ""),
                "errors": state["errors"]}
        answer = llm.ask("Верни полный анализ с исправленными цитатами. Данные:\n"
                         + json.dumps(data, ensure_ascii=False), system_prompt=SYSTEM_PROMPT)
        content, cost = answer.content, answer.usage
    usage = state["token_usage"]
    usage.add("Analyzer", cost)
    return dict(analysis=content, refined=True, token_usage=usage)


def validate(state):
    """Проверить также итоговый текст после ответа инструмента."""
    text = state["analysis"]
    errors = invalid_quotes(state["text"], text)
    if "важные факты" in text.lower() and not QUOTES.search(text):
        errors.append("Добавь дословные цитаты из источника")
    return {"errors": errors}


def format_output(state):
    """Заменить только неподтверждённые выдержки, сохранив остальной текст."""
    text = state["analysis"]
    if state["errors"]:
        def replace(match):
            """Не удалять соседнюю достоверную цитату или весь абзац."""
            if invalid_quotes(state["text"], match.group()):
                return "[цитата не подтверждена]"
            return match.group()

        text = QUOTES.sub(replace, text) + "\nНе все цитаты удалось подтвердить."
    return {"analysis": text}
