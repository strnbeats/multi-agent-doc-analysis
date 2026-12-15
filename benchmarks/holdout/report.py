"""Generate a local comparison report from a completed paired run."""
import argparse
import csv
from html import escape
from pathlib import Path


STYLE = """
body{max-width:1080px;margin:40px auto;padding:0 20px;font:16px/1.5 system-ui;color:#172e3c}
h1,h2{line-height:1.2;letter-spacing:-.03em}h2{margin-top:2em}
section{overflow:auto}table{border-collapse:collapse;width:100%;margin-bottom:20px}
th,td{text-align:right;border-bottom:1px solid #d5e0df;padding:10px}
th:first-child,td:first-child{text-align:left}th{font-size:14px;background:#eff4f4}
tbody tr:last-child{background:#e2f5ee;font-weight:600}
details{border-top:1px solid #ccdad8;padding:12px 0}
summary{cursor:pointer;font-weight:600}small{color:#436272}
article{white-space:pre-wrap;overflow-wrap:anywhere;padding:16px;background:#f4f7f8}
strong{color:#036451}h3{margin-bottom:6px}
@media print{body{margin:0}details{break-before:page}}
"""
LABELS = {"single": "Один запрос", "before": "Прежний граф", "after": "Новый граф"}
ROUTES = {"full": "полный", "chunks": "по фрагментам", "verbatim": "дословная справка",
          "single": "один запрос"}
STATUS = {"": "без отдельной проверки", "needs_review": "нужна сверка",
          "no_flags": "без замечаний", "not_evaluated": "не проверено"}


def read(root, name):
    with (root / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def render(root, title):
    rows = read(root, "results.csv")
    totals = [r for r in read(root, "summary.csv") if r["group"] == "all"]
    yield f"<h2>{escape(title)}</h2><section><table><thead><tr>"
    for label in ["Режим", "Зачёт", "Нужна сверка", "Без оценки", "Токены", "Из них итоговая сверка", "Время, с"]:
        yield f"<th>{label}</th>"
    yield "</tr></thead><tbody>"
    for r in totals:
        yield "<tr>"
        for value in [LABELS[r["mode"]], r["passed"] + "/" + r["n"], r["needs_review"] or "—",
                      r["not_evaluated"] or "—", r["tokens"], r["verification"] if r["mode"] != "single" else "—",
                      r["seconds"]]:
            yield f"<td>{escape(value)}</td>"
        yield "</tr>"
    yield "</tbody></table></section>"
    for name in dict.fromkeys(r["id"] for r in rows):
        group = [r for r in rows if r["id"] == name]
        first = group[0]
        yield f'<details><summary>{escape(name)}. {escape(first["reference"])}</summary>'
        yield f'<h3>Источник</h3><article>{escape(first["source"])}</article>'
        for r in group:
            yield f'<h3>{LABELS[r["mode"]]}</h3>'
            yield (f'<small>{ROUTES[r["route"]]}, {STATUS[r["status"]]}, '
                   f'{int(r["tokens"])} токенов, {float(r["seconds"]):.2f} с</small>')
            if r["missing"]:
                yield f'<p>Не найдены маркеры <code>{escape(r["missing"])}</code></p>'
            yield f'<article>{escape(r["report"])}</article>'
        yield "</details>"


def write_report(root):
    with (root / "report.html").open("w", encoding="utf-8") as out:
        out.write('<!doctype html><html lang="ru"><meta charset="utf-8">'
                  '<meta name="viewport" content="width=device-width, initial-scale=1">'
                  '<title>Сравнение маршрутов анализа</title><style>' + STYLE + '</style><body>')
        out.write('<h1>Сравнение маршрутов анализа документов</h1>'
                  '<p>Зачёт означает, что все заданные маркеры найдены в основной части отчёта. '
                  'Статус проверки относится к отчёту, а не к истинности исходника. '
                  'Откройте строку с эталоном, чтобы сопоставить три ответа с документом.</p>')
        for path, title in [(root / "validation", "Отложенная выборка"),
                            (root, "Рабочая выборка после доработки Final"),
                            (root / "pilot", "Рабочая выборка до доработки Final")]:
            if (path / "results.csv").exists():
                out.writelines(render(path, title))
        out.write('</body></html>')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    write_report(parser.parse_args().root)
