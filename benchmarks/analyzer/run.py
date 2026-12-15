"""Парный замер только Analyzer. Передаёт GigaChat исключительно синтетические тексты."""
import argparse
import json
import time
from pathlib import Path

from multi_agent_docs.agents.analyzer import analyzer
from multi_agent_docs.llm.client import RetryingLLM, get_default_client
from multi_agent_docs.models import TokenUsage

ROOT = Path(__file__).parent


class MeasuredClient(RetryingLLM):
    """Считать логические шаги независимо от технических повторов."""
    calls = tools = 0

    def tool_turn(self, request):
        """Учесть вызовы модели и фактические запросы функции."""
        turn = super().tool_turn(request)
        self.calls += 1
        self.tools += int(bool(turn.message.function_call))
        return turn

    def ask(self, *args, **kwargs):
        """Учесть обычный запрос и исправление."""
        self.calls += 1
        return super().ask(*args, **kwargs)


def run():
    """Записать ответы по одному с возможностью продолжить прерванную серию."""
    parser = argparse.ArgumentParser()
    parser.add_argument("version", choices=["dev", "team"])
    parser.add_argument("name", help="Новое имя серии без расширения")
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error("Укажите простое имя серии")
    rows = (ROOT / "sources.txt").read_text(encoding="utf8").splitlines()
    if args.version == "team":
        rows = [json.loads(line)["source"] for line in (ROOT / "team-before.jsonl").read_text().splitlines()]
    path = ROOT / ("run_" + args.name + ".jsonl")
    done = path.read_text().splitlines() if path.exists() else []
    client = get_default_client()
    with path.open("a", encoding="utf8") as out:
        for i, line in enumerate(rows, 1):
            source = line.split("|", 1)[-1].replace("\\n", "\n")
            if i <= len(done):
                previous = json.loads(done[i-1])
                assert previous["source"] == source and previous["model"] == client.model
                continue
            start = time.monotonic()
            llm = MeasuredClient(client)
            result = analyzer(dict(text=source, llm=llm, token_usage=TokenUsage()))
            row = dict(id=i, source=source, model=client.model, output=result["analysis"],
                       calls=llm.calls, tools=llm.tools,
                       tokens=result["token_usage"].total_tokens, seconds=round(time.monotonic()-start, 2))
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            print(i, row["tokens"], flush=True)


if __name__ == "__main__":
    run()
