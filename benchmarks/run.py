"""Run from repo root: PYTHONPATH=src python benchmarks/run.py before"""
import json, re, sys, subprocess, time
from pathlib import Path
from datetime import datetime, timezone
from multi_agent_docs.graph import analyzer, summary, fact_checker, final_agent, verify_final, route_review, mark_no_flags, mark_needs_review
from multi_agent_docs.models import TokenUsage
from multi_agent_docs.config import Settings
from multi_agent_docs.llm.client import RetryingLLM, get_default_client

base = Path(__file__).parent
cases = (base/'cases.txt').read_text(encoding='utf8').splitlines()


def jobs(line):
    name, source, claim, anchors, hints, issue = line.split('|')
    flags = [] if issue == 'OK' else [issue]
    payload = dict(verification_summary='Замечаний нет' if not flags else issue,
                   doubtful_claims=flags, contradictions=[],
                   neuroslop=dict(probability=0.1, explanation='Учебный пример'))
    return [
        (analyzer, 'analysis', dict(text=source)),
        (summary, 'summary', dict(analysis=source)),
        (fact_checker, 'fact_check', dict(text=source, analysis=claim)),
        (final_agent, 'final', dict(analysis=source, summary=claim, fact_check=payload)),
        (verify_final, 'final_review', dict(source_chunks=[dict(chunk_id='1', text=source)], final=claim))]


def run():
    target = base / (sys.argv[1]+'.jsonl')
    sha = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
    model = Settings.from_env().gigachat_model
    done = set()
    if target.exists():
        for row in map(json.loads,target.read_text().splitlines()):
            if (row['sha'],row['model'],row['case']) != (sha,model,cases[row['id']-1]):
                raise ValueError('Different source or model. Choose a new run name.')
            if 'error' not in row:
                done.add((row['id'],row['agent']))
    llm = RetryingLLM(get_default_client())
    errors = 0
    with target.open('a', encoding='utf8') as out:
        for i,line in enumerate(cases,1):
            for fn,key,data in jobs(line):
                if (i,key) in done:
                    continue
                row = dict(id=i,case=line,agent=key,sha=sha,model=model,input=data,
                           utc=datetime.now(timezone.utc).isoformat())
                start = time.monotonic()
                retries = llm.retries
                try:
                    result = fn(dict(data,llm=llm,token_usage=TokenUsage()))
                    if key == 'final_review':
                        mark = mark_no_flags if route_review(result)=='no_flags' else mark_needs_review
                        result[key] = mark(result)[key]
                    row.update(output=result[key],usage=result['token_usage'].model_dump())
                    errors = 0
                except Exception as exc:
                    row['error'] = type(exc).__name__
                    errors += 1
                row.update(seconds=round(time.monotonic()-start,3),retries=llm.retries-retries)
                print(json.dumps(row,ensure_ascii=False),file=out,flush=True)
                print(i,key,row['seconds'],row.get('error','ok'),flush=True)
                if errors >= 3:
                    raise SystemExit('Three consecutive failures')


if __name__ == '__main__':
    run()
