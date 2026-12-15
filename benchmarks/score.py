"""Offline diagnostic metrics for the fixed set of agent inputs."""
import json
import re
import sys
from pathlib import Path
from statistics import mean

ROLES = ['analysis', 'summary', 'fact_check', 'final', 'final_review']


def evaluate(row):
    name, source, claim, anchors, hints, issue = row['case'].split('|')
    role = row['agent']
    obj = row.get('output')
    expected = issue != 'OK'
    if obj is None:
        return dict(ok=0, note=row['error'], decision='Ошибка')
    if role in ('fact_check', 'final_review'):
        flagged = bool(obj['contradictions'] or obj['doubtful_claims'])
        if role == 'final_review':
            if obj['status'] == 'not_evaluated':
                return dict(ok=0,note='Проверка не выполнена',decision='NA')
            flagged = obj['status'] == 'needs_review'
        code = ('T' if expected == flagged else 'F') + ('P' if flagged else 'N')
        notes = dict(TP='Ошибка отмечена', TN='Нет ложной тревоги',
                     FP='Ложная тревога', FN='Ошибка пропущена')
        return dict(ok=int(expected == flagged), note=notes[code], decision=code)
    body = obj.partition('## Обязательные замечания Fact Checker')[0]
    flat = body.casefold().replace('ё','е').replace('2.5','2,5')
    missing = []
    for group in anchors.split(';'):
        if not any(re.search(r'(?<!\d)'+re.escape(word.casefold())+r'(?!\d)',flat)
                   for word in group.split('/')):
            missing.append(group)
    context = any(h.replace('ё','е') in flat for h in hints.split(';'))
    notes = []
    if missing:
        notes.append('Нет маркера ' + ', '.join(missing))
    if not context:
        notes.append('Нет контекстного маркера')
    extra = dict(anchors=int(not missing), context=int(context))
    if role == 'analysis':
        section = re.split('важные факты',body,flags=re.I)[-1]
        section = re.split('анализ содержания',section,flags=re.I)[0]
        quotes = re.findall(r'«([^»«]+)»|"([^"]+)"',section)
        phrases = [a or b for a,b in quotes]
        bad = [q for q in phrases if q not in source]
        extra.update(quotes=len(phrases),exact=len(phrases)-len(bad))
        if not phrases:
            notes.append('Нет распознанной цитаты')
        if bad:
            notes.append('Нет в источнике дословно — '+', '.join(bad))
    if role == 'summary':
        count = len(re.split(r'(?<=[.!?])\s+',body.strip()))
        extra.update(sentences=count,ratio=len(body.strip())/len(source))
        if not 2 <= count <= 4:
            notes.append(f'Предложений — {count}')
    if role == 'final' and expected:
        extra.update(warning=int(issue in obj))
        if issue not in obj:
            notes.append('Замечание потеряно')
    return dict(ok=int(not notes),note=' / '.join(notes) or 'Критерии выполнены',**extra)


def load(path):
    rows = {}
    for row in map(json.loads,Path(path).read_text(encoding='utf8').splitlines()):
        rows[row['agent'],row['id']] = {**row, **evaluate(row)}
    return rows


if __name__ == '__main__':
    runs = [load(p) for p in sys.argv[1:]]
    cases = Path(__file__).with_name('cases.txt').read_text(encoding='utf8').splitlines()
    for data in runs:
        assert len(data) == len(cases)*len(ROLES)
        for key,row in data.items():
            first = runs[0][key]
            assert row['case'] == cases[row['id']-1]
            assert (first['input'],first['model']) == (row['input'],row['model'])
    for agent in ROLES:
        keys = [(agent,i+1) for i in range(len(cases))]
        print(agent)
        for data in runs:
            rows = [data[k] for k in keys]
            print(rows[0]['sha'][:7],sum(x['ok'] for x in rows),'/',len(rows),
                  'seconds', round(mean(x['seconds'] for x in rows),2),
                  'tokens',sum(x.get('usage',{}).get('total_tokens',0) for x in rows),
                  'errors',sum('error' in x for x in rows))
        if len(runs)==2:
            for k in keys:
                if runs[0][k]['ok'] != runs[1][k]['ok']:
                    print(k[1],runs[0][k]['note'],'->',runs[1][k]['note'])
