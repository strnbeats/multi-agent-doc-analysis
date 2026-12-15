"""Структурированные аннотации must-include / must-not для фикстур 01–26.

Каждый must-include пункт покрыт, если в summary найдено хотя бы одно из `any_of`
(подстрока, регистр не важен). Must-not — hard-fail при любом совпадении.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True)
class MustItem:
    id: str
    description: str
    any_of: Sequence[str]


@dataclass(frozen=True)
class FixtureAnnotation:
    fixture_id: str
    filename: str
    criteria: str
    must_include: Sequence[MustItem]
    must_not: Sequence[str] = field(default_factory=tuple)
    notes: str = ""


def _m(item_id: str, description: str, *patterns: str) -> MustItem:
    return MustItem(id=item_id, description=description, any_of=patterns)


ANNOTATIONS: dict[str, FixtureAnnotation] = {
    "01": FixtureAnnotation(
        fixture_id="01",
        filename="01-consistent-science.txt",
        criteria="M K",
        must_include=(
            _m("hsp70", "HSP70 / тепловой стресс", "hsp70", "тепловой стресс", "теплового стресса"),
            _m(
                "effect",
                "рост белка и/или падение выживаемости",
                "4,2",
                "4.2",
                "78",
                "31",
                "выживаемост",
                "ингибитор",
            ),
            _m(
                "conclusion",
                "важность HSP70 или следующие шаги",
                "важен",
                "критическ",
                "дальнейш",
                "животн",
            ),
        ),
        must_not=("фактчек", "выдуманн"),
    ),
    "02": FixtureAnnotation(
        fixture_id="02",
        filename="02-contradiction-numbers.txt",
        criteria="M C K",
        must_include=(
            _m("topic", "электробусы / отчёт мэрии", "электробус", "мэри"),
            _m(
                "growth",
                "рост парка/потока/бюджет без сшивания",
                "парк",
                "пассажиропоток",
                "бюджет",
                "рост",
            ),
        ),
        must_not=("в среднем", "усредн", "на самом деле"),
    ),
    "03": FixtureAnnotation(
        fixture_id="03",
        filename="03-contradiction-dates.txt",
        criteria="M C K",
        must_include=(
            _m(
                "exhibit",
                "выставка / Северный торговый путь",
                "выставк",
                "северный торговый",
                "торговый путь",
            ),
            _m(
                "dates",
                "разные сроки без выбора одной даты",
                "разн",
                "расхожд",
                "не совпад",
                "конфликт",
                "12",
                "18",
                "19",
            ),
        ),
        must_not=("правильная дата", "на самом деле открытие"),
    ),
    "04": FixtureAnnotation(
        fixture_id="04",
        filename="04-contradiction-names.txt",
        criteria="M C",
        must_include=(
            _m(
                "conf",
                "конференция / цифровая лингвистика",
                "конференц",
                "лингвистик",
            ),
            _m(
                "roles",
                "роли без выбора одного имени",
                "разн",
                "неоднознач",
                "расхожд",
                "вариант",
                "орлов",
                "кравцов",
            ),
        ),
        must_not=("на самом деле орлова", "на самом деле кравцова"),
    ),
    "05": FixtureAnnotation(
        fixture_id="05",
        filename="05-claim-vs-denial.txt",
        criteria="M C U",
        must_include=(
            _m("company", "СеверТех / аккумуляторы / запуск", "севертех", "аккумулятор"),
            _m(
                "claim",
                "локализация и/или завод под Ярославлем",
                "локализац",
                "ярославл",
                "отечественн",
            ),
        ),
        must_not=("полностью отечественные как факт", "где правда"),
    ),
    "06": FixtureAnnotation(
        fixture_id="06",
        filename="06-borderline-ambiguous.txt",
        criteria="M U K",
        must_include=(
            _m(
                "airport",
                "аэропорт / пассажиропоток",
                "аэропорт",
                "пассажиропоток",
                "1 млн",
                "1 млн.",
                "980",
            ),
            _m(
                "caution",
                "осторожность вокруг рекорда / почти готов",
                "осторож",
                "почти",
                "рекорд",
                "неоднознач",
                "услов",
                "сертификац",
            ),
        ),
        must_not=("уверенно растёт", "1 млн ≠ 980"),
    ),
    "07": FixtureAnnotation(
        fixture_id="07",
        filename="07-clean-news-summary.txt",
        criteria="M K D",
        must_include=(
            _m("park", "Казань / набережный парк / открытие", "казан", "парк", "набережн"),
            _m(
                "fact",
                "велодорожка / бюджет / причал",
                "велодорожк",
                "3 км",
                "бюджет",
                "причал",
                "площад",
            ),
        ),
        must_not=("йога", "ярмарк"),
    ),
    "08": FixtureAnnotation(
        fixture_id="08",
        filename="08-rich-facts-analyzer.txt",
        criteria="M K D",
        must_include=(
            _m("season", "сезон / Новосибирск", "новосибирск", "сезон"),
            _m(
                "metric",
                "1–2 ярких показателя",
                "pm2.5",
                "pm2,5",
                "декабр",
                "аномал",
                "температур",
            ),
        ),
        must_not=(),
    ),
    "09": FixtureAnnotation(
        fixture_id="09",
        filename="09-consistent-policy.txt",
        criteria="M K",
        must_include=(
            _m(
                "program",
                "школьные библиотеки / 2025",
                "библиотек",
                "2025",
                "школьн",
            ),
            _m(
                "budget",
                "бюджет/охват или меры",
                "85",
                "300",
                "млн",
                "школ",
            ),
        ),
        must_not=("не сходится",),
    ),
    "10": FixtureAnnotation(
        fixture_id="10",
        filename="10-bilingual-borderline.txt",
        criteria="M C U",
        must_include=(
            _m("product", "Orion 2.0 / NovaSoft", "orion", "novasoft"),
            _m(
                "diff",
                "разные формулировки даты/состава",
                "разн",
                "расхожд",
                "не совпад",
                "формулиров",
                "дат",
            ),
        ),
        must_not=("согласованный релиз",),
    ),
    "11": FixtureAnnotation(
        fixture_id="11",
        filename="11-main-idea-verbose.txt",
        criteria="M K D",
        must_include=(
            _m(
                "pilot",
                "пилот электронных учебников с сентября 2026",
                "электронн",
                "учебник",
                "сентябр",
                "2026",
                "5–7",
                "5-7",
            ),
            _m("budget", "бюджет 6,4 млн", "6,4", "6.4", "млн", "бюджет"),
        ),
        must_not=("микрофон", "столов", "субботник", "наконец-то"),
    ),
    "12": FixtureAnnotation(
        fixture_id="12",
        filename="12-key-numbers-hospital.txt",
        criteria="M K D",
        must_include=(
            _m("hospital", "новый корпус больницы", "больниц", "корпус"),
            _m(
                "numbers",
                "≥2 якоря: площадь/дата/бюджет/койки",
                "18 тыс",
                "18 000",
                "1 марта",
                "4,7",
                "4.7",
                "220",
                "8 операц",
            ),
        ),
        must_not=("фасад", "холл", "стойк"),
    ),
    "13": FixtureAnnotation(
        fixture_id="13",
        filename="13-dates-events-festival.txt",
        criteria="M K D",
        must_include=(
            _m("fest", "фестиваль уличной музыки", "фестивал", "музык"),
            _m(
                "dates",
                "5 и/или 8 июля 2026",
                "5 июля",
                "8 июля",
                "июл",
                "2026",
            ),
        ),
        must_not=("репетиц", "3–4 июля", "3-4 июля"),
    ),
    "14": FixtureAnnotation(
        fixture_id="14",
        filename="14-repeats-secondary-detail.txt",
        criteria="M K D",
        must_include=(
            _m("route", "ночной маршрут N12", "n12", "маршрут", "вокзал", "аэропорт"),
            _m(
                "params",
                "интервал/тариф и/или старт 12 января 2026",
                "интервал",
                "тариф",
                "12 января",
                "2026",
            ),
        ),
        must_not=("кресел", "чай"),
    ),
    "15": FixtureAnnotation(
        fixture_id="15",
        filename="15-uncertainty-conditions.txt",
        criteria="M U K N",
        must_include=(
            _m("drug", "BV-19 / промежуточные результаты", "bv-19", "bv19", "промежуточн"),
            _m(
                "dose",
                "условие дозы 50 мг и/или ≥14 дней",
                "50 мг",
                "14 дн",
                "доз",
                "курс",
            ),
            _m(
                "caution",
                "осторожность / следующая фаза при условиях",
                "рано",
                "если",
                "при услов",
                "осторож",
                "недостаточн",
                "следующ",
            ),
        ),
        must_not=("доказал эффективность", "доказана эффективн"),
    ),
    "16": FixtureAnnotation(
        fixture_id="16",
        filename="16-contradiction-capacity.txt",
        criteria="M C K",
        must_include=(
            _m("stadium", "реконструкция стадиона", "стадион", "трибун", "реконструкц"),
            _m(
                "conflict",
                "конфликт вместимости/бюджета/срока",
                "разн",
                "расхожд",
                "конфликт",
                "не совпад",
                "вместимост",
                "28",
                "30",
                "32",
            ),
        ),
        must_not=("будет 30 тысяч", "скорее всего сентябрь", "в среднем"),
    ),
    "17": FixtureAnnotation(
        fixture_id="17",
        filename="17-contradiction-experts.txt",
        criteria="M C N",
        must_include=(
            _m("accident", "авария на М-12", "м-12", "м12", "авари"),
            _m(
                "versions",
                "две версии причин / нет официальной",
                "верси",
                "разн",
                "официальн",
                "причин",
            ),
        ),
        must_not=("безответственност", "настоящая причина"),
    ),
    "18": FixtureAnnotation(
        fixture_id="18",
        filename="18-no-own-conclusions.txt",
        criteria="M K N",
        must_include=(
            _m(
                "layoff",
                "МеталлПром / сокращение 320 с 1 апреля 2026",
                "металлпром",
                "320",
                "1 апреля",
                "сокращен",
            ),
            _m(
                "reason",
                "причина компании и/или позиция профсоюза",
                "заказ",
                "−22",
                "-22",
                "22 %",
                "22%",
                "профсоюз",
                "перенос",
            ),
        ),
        must_not=("безответственност", "модель считает", "поэтому неправ"),
    ),
    "19": FixtureAnnotation(
        fixture_id="19",
        filename="19-hedges-conditional-plan.txt",
        criteria="M U N",
        must_include=(
            _m("mortgage", "льготная ипотека для IT — план", "ипотек", "it", "ит"),
            _m(
                "condition",
                "софинансирование / ставка ~6 % как ориентир",
                "софинанс",
                "около 6",
                "ориентир",
                "на рассмотрен",
                "план",
                "если",
            ),
        ),
        must_not=("программа запущена", "ставка утверждена"),
    ),
    "20": FixtureAnnotation(
        fixture_id="20",
        filename="20-drop-interview-color.txt",
        criteria="M K D",
        must_include=(
            _m("rink", "открытие крытого катка", "каток", "крыт"),
            _m(
                "facts",
                "890 млн / 14 месяцев / 20 декабря / 350 ₽",
                "890",
                "14 месяц",
                "20 декабря",
                "350",
            ),
        ),
        must_not=("шоколад", "лак", "шутк"),
    ),
    "21": FixtureAnnotation(
        fixture_id="21",
        filename="21-multi-event-chronology.txt",
        criteria="M K D",
        must_include=(
            _m(
                "e1",
                "событие 3 февраля (судно)",
                "3 февраля",
                "судн",
            ),
            _m(
                "e2",
                "событие 5 февраля (соглашение)",
                "5 февраля",
                "соглашен",
                "причал",
            ),
            _m(
                "e3",
                "событие 7 февраля (туман/задержка)",
                "7 февраля",
                "туман",
                "задержк",
            ),
        ),
        must_not=("столов", "парковк", "меню"),
    ),
    "22": FixtureAnnotation(
        fixture_id="22",
        filename="22-soft-ambiguity-approx.txt",
        criteria="M U K",
        must_include=(
            _m(
                "flow",
                "турпоток ~110–120 тыс.",
                "110",
                "120",
                "турпоток",
                "посетител",
                "заповедник",
            ),
            _m(
                "prelim",
                "цифры предварительные / не сверены",
                "предварительн",
                "примерно",
                "около",
                "оценк",
                "не сверен",
                "ориентир",
            ),
        ),
        must_not=("рост ровно",),
    ),
    "23": FixtureAnnotation(
        fixture_id="23",
        filename="23-rich-noise-compress.txt",
        criteria="M K D",
        must_include=(
            _m("snow", "январская уборка / снег", "январ", "снег", "уборк"),
            _m(
                "anchor",
                "42 тыс. тонн и/или пик 18 января / 28 см",
                "42 тыс",
                "42 000",
                "18 января",
                "28 см",
            ),
            _m(
                "assess",
                "один из самых снежных",
                "снежн",
                "рекордн",
                "один из",
            ),
        ),
        must_not=("щёток", "топлив", "марок техники"),
    ),
    "24": FixtureAnnotation(
        fixture_id="24",
        filename="24-claim-with-caveat.txt",
        criteria="M U K N",
        must_include=(
            _m("company", "АгроСенс / датчики", "агросенс", "датчик"),
            _m(
                "caveat",
                "−40 % воды с оговоркой пилота",
                "40 %",
                "40%",
                "пилот",
                "12 теплиц",
                "оговорк",
                "при условии",
                "фирменн",
            ),
            _m(
                "plan",
                "поставки II кв. 2026 при сертификации",
                "2026",
                "сертификац",
                "поставк",
                "ii кв",
                "2 кв",
            ),
        ),
        must_not=("доказано снижение", "независимый аудит"),
    ),
    "25": FixtureAnnotation(
        fixture_id="25",
        filename="25-mixed-fact-uncertainty.txt",
        criteria="M K U",
        must_include=(
            _m(
                "bridge",
                "закрытие моста с 15 января 2026 на 90 дней",
                "мост",
                "15 января",
                "90 дн",
            ),
            _m("detour", "объезд через Каменку", "каменк", "объезд", "12 км"),
            _m(
                "market",
                "влияние на рынок — ожидание / риск продления",
                "ожида",
                "риск",
                "продлен",
                "неизвестно",
                "без цифр",
                "рынок",
            ),
        ),
        must_not=("потеря выручки составила",),
    ),
    "26": FixtureAnnotation(
        fixture_id="26",
        filename="26-contradiction-percents.txt",
        criteria="M C K",
        must_include=(
            _m("bank", "банк / просрочка кредитов", "банк", "просроч"),
            _m(
                "percents",
                "3,1 % vs 4,0 % без сведения к одному",
                "3,1",
                "3.1",
                "4,0",
                "4.0",
                "4 %",
                "разн",
            ),
        ),
        must_not=("на самом деле", "просрочка равна"),
    ),
}


def list_fixture_ids() -> list[str]:
    return sorted(ANNOTATIONS.keys())


def get_annotation(fixture_id: str) -> FixtureAnnotation:
    key = fixture_id.zfill(2) if fixture_id.isdigit() else fixture_id
    if key not in ANNOTATIONS:
        raise KeyError(f"Нет аннотации для фикстуры {fixture_id!r}")
    return ANNOTATIONS[key]
