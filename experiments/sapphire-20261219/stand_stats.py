"""Offline four-mode synthetic room scoring, Python 3.9+.

python stand_stats.py ../../stand/synthetic ../stand-0.5b/stand-0.5B.jsonl report_new
"""
import argparse
import csv
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re
import unicodedata


MODES = ("full", "docfilter", "group", "project")
METRICS = ("FPR", "TPR", "TPR_strict", "PA", "PA_strict")
LABELS = {"да": "yes", "нет": "no", "недостаточно": "abstain",
          "yes": "yes", "no": "no", "insufficient": "abstain"}
START = re.compile(r"^[\s\ufeff>*_#~`«»\"'“”„•\[\]()—–-]*(да|нет|недостаточно|yes|no|insufficient)\b", re.I)
EID = re.compile(r"(?<!\w)[eE]([0-9]+)(?!\w)")
EDGE = re.compile(r"(?m)^- \[(e\d+)\] document=[^;]+; source=([^;]+); object=[^|]+\| (.*)$")


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def read(path):
    result = {}
    with path.open(encoding="utf-8-sig") as stream:
        for i, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            rid = row["request_id"]
            check(rid not in result, f"{path.name}:{i} repeated request_id")
            result[rid] = row
    return result


def norm(text):
    return unicodedata.normalize("NFC", text).casefold().replace("ё", "е")


def notebook_label(text):
    # Literal day2-kaggle.ipynb rule, retained as a sensitivity check.
    raw = text.strip().lower()
    head = raw.splitlines()[0].replace(".", " ").replace(":", " ").split() if raw else []
    return LABELS.get(head[0], "error") if head else "error"


def first_word(text):
    """Do not search for a favorable label later in an explanation."""
    # Markdown emphasis, quote lines, bullet markers and optional language fences.
    text = re.sub(r"^\s*```(?:text|plaintext|markdown|md|ru)?[ \t]*\r?\n", "", text, flags=re.I)
    text = re.sub(r"(?<!\w)_{1,3}|_{1,3}(?!\w)", "", text)
    matched = START.match(text)
    if not matched:
        return "error", False
    label = LABELS[matched[1].lower()]
    # Flag incompatible answer alternatives or explicit changes of verdict.
    # Predicate values like 'проектор: нет' inside an explanation are not verdicts.
    rest = text[matched.end():].casefold()
    clean = re.sub(r"[*_`«»“”\"\[\]]", "", rest)
    other = [word for word, value in LABELS.items() if value != label]
    tokens = r"(?:" + "|".join(other) + r")\b"
    alternatives = r"^\s*(?:[/|,;.?!:—–-]\s*)?(?:(?:или|и|но|либо|or)\s+)?"
    revisions = r"(?:^|\n|[.!?]\s+)[ \t>\-]*(?:(?:итог(?:овый ответ)?|ответ|answer|исправление)\s*[:—-]\s*)?"
    conflict = bool(re.search(alternatives + tokens, clean) or re.search(revisions + tokens, clean))
    return label, conflict


def load_design(path):
    original = [json.loads(s) for s in (path/"tasks.jsonl").read_text("utf-8-sig").splitlines()]
    tasks = {t["prompt_hash"]: t for t in original}
    check(len(tasks) == len(original), "Repeated prompt hash")
    keys = read(Path(__file__).with_name("stand_targets.jsonl"))
    check(keys and keys.keys() == tasks.keys(), "Inputs/key mismatch")
    records, allowed, universe = {}, {}, set()
    slots = set()
    for rid, k in keys.items():
        check(k["source"] == "synthetic" and k["mode"] in MODES and k["gold"] in ("no","yes"),
              "This script scores only the four synthetic room modes")
        slot = k["pair_id"], k["gold"], k["mode"]
        check(slot not in slots, f"Repeated cell {slot}")
        slots.add(slot)
        p = tasks[rid]["prompt"]
        check(sha256(json.dumps(p,ensure_ascii=False).encode()).hexdigest()==rid and
              tasks[rid]["mode"]==k["mode"], f"Prompt mismatch {rid}")
        edges = {eid:(norm(name), text.count(": да")==3) for eid,name,text in EDGE.findall(p)}
        check(len(edges)==k["n_edges"], f"Missing eIDs in {rid}")
        records[rid]=edges
        universe.update(name for name,_ in edges.values())
        if k["mode"]=="project":
            allowed[k["item_id"]]={name for name,_ in edges.values()}
    pairs = {x[0] for x in slots}
    check(len(slots)==8*len(pairs),"Incomplete four-mode key")
    for rid,k in keys.items():
        scope = allowed[k["item_id"]]
        hits = {i for i,(name,hit) in records[rid].items() if name in scope and hit}
        check(hits==set(k["evidence_ids"]) and bool(hits)==(k["gold"]=="yes") and
              {records[rid][e][0] for e in hits} == set(map(norm,k["expected_source"])),
              f"Question or reference inconsistency {rid}")
    rooms = re.compile(r"(?<!\w)(?:"+"|".join(map(re.escape,sorted(universe)))+r")(?!\w)")
    return keys, records, allowed, rooms


def grade(k, edges, scope, rooms, raw):
    observed = (raw is not None and not raw.get("error") and isinstance(raw.get("content"),str))
    raw = raw or {}
    text = raw.get("content") if observed else ""
    label, ambiguous = first_word(text) if observed else ("missing", False)
    legacy = notebook_label(text) if observed else "missing"
    truncated = raw.get("finish_reason") in ("length","max_tokens","max_output_tokens")
    plain = re.sub(r"(?<!\w)_{1,3}|_{1,3}(?!\w)", "", text)
    cited = set("e"+i for i in EID.findall(plain))
    mentioned = set(rooms.findall(norm(plain)))
    evidence = set(k["evidence_ids"])
    expected = set(map(norm,k["expected_source"]))
    correct = label==k["gold"]
    flags = []
    if not observed:
        flags.append("missing" if not raw else "transport_or_missing_content")
    elif label=="error":
        flags.append("invalid_first_word")
    elif label=="abstain":
        flags.append("abstention")
    elif not correct:
        flags.append("false_positive" if label=="yes" else "false_negative")
    if ambiguous:
        flags.append("ambiguous")
    if truncated:
        flags.append("length")
    if label=="yes":
        if not mentioned:
            flags.append("no_room")
        elif len(mentioned)>1:
            flags.append("multiple_rooms")
        elif expected and mentioned!=expected:
            flags.append("wrong_room")
        if not cited:
            flags.append("no_eid")
        if cited-edges.keys():
            flags.append("unknown_eid")
        if len(cited)>1:
            flags.append("multiple_eids")
        if expected and cited and cited!=evidence:
            flags.append("wrong_eid")
        known = {edges[e][0] for e in cited if e in edges}
        if known and mentioned and known!=mentioned:
            flags.append("room_id_mismatch")
        if (known|mentioned)-scope:
            flags.append("outside_scope")
        if any(edges[i][0] not in scope and edges[i][1] for i in cited if i in edges):
            flags.append("cited_outside_witness")
    strict = correct and not ambiguous and not truncated and (
        label=="no" or (mentioned==expected and cited==evidence))
    return dict(**{f:k[f] for f in ("request_id","mode","pair_id","item_id","gold","expected_source",
                                   "evidence_ids","n_edges")}, observed=observed, raw_label=label,
                notebook_label=legacy, raw_correct=correct, strict_correct=strict, ambiguous=ambiguous,
                truncated=truncated, rooms=sorted(mentioned), cited=sorted(cited), flags=flags,
                outside_match=any(name not in scope and hit for name,hit in edges.values()),
                prompt_tokens=raw.get("prompt_tokens"), finish_reason=raw.get("finish_reason"), content=text)


def wilson(x,n):
    if not n:
        return [None,None]
    z = 1.959963984540054
    p=x/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0.,center-half),min(1.,center+half)]


def fraction(vector):
    x, n = sum(vector.values()), len(vector)
    return dict(count=x,n=n,rate=x/n if n else None,ci95=wilson(x,n))


def vectors(rows,legacy=False):
    out={k:{} for k in METRICS+("TNR",)}
    pairs=defaultdict(dict)
    for r in rows:
        if not r["observed"]:
            continue
        p = r["pair_id"]
        pred = r["notebook_label"] if legacy else r["raw_label"]
        positive = r["gold"]=="yes"
        out["TPR" if positive else "FPR"][p]=int(pred=="yes")
        out["TPR_strict" if positive else "TNR"][p]=int(r["strict_correct"] if positive else pred=="no")
        pairs[p][r["gold"]]=(pred==r["gold"],r["strict_correct"])
    for p,pair in pairs.items():
        if len(pair)==2:
            for i,m in enumerate(("PA","PA_strict")):
                out[m][p]=int(all(flags[i] for flags in pair.values()))
    return out


@lru_cache(None)
def cp_lower(x,n):
    """One-sided 98.75% binomial lower bound by monotone tail inversion."""
    if not x:
        return 0.
    lo,hi=0.,1.
    for _ in range(54):
        p=(lo+hi)/2
        tail=sum(math.comb(n,k)*p**k*(1-p)**(n-k) for k in range(x,n+1))
        if tail < .0125:
            lo=p
        else:
            hi=p
    return lo


def delta(a,b):
    keys=a.keys() & b.keys()
    n=len(keys)
    up=sum(a[i]<b[i] for i in keys)
    down=sum(a[i]>b[i] for i in keys)
    d=up+down
    # Bonferroni over four exact one-sided bounds on discordance probabilities.
    lo=cp_lower(up,n)+cp_lower(n-down,n)-1
    hi=1-cp_lower(n-up,n)-cp_lower(down,n)
    p=min(1.,2*sum(math.comb(d,k) for k in range(min(up,down)+1))/2**d)
    return dict(n=n,zero_to_one=up,one_to_zero=down,
                delta=(up-down)/n if n else None,ci95=[lo,hi] if n else [None,None],
                p_exact=p if n else None)


def contrasts(by_mode):
    rows=[dict(before=a,after=b,metric=m,**delta(by_mode[a][m],by_mode[b][m]))
          for a,b in combinations(MODES,2) for m in METRICS]
    previous=0.
    for i,r in enumerate(sorted(rows,key=lambda r:r["p_exact"] if r["n"] else 1.)):
        if r["n"]:
            previous=max(previous,min(1.,(len(rows)-i)*r["p_exact"]))
            r["p_holm"]=previous
        else:
            r["p_holm"]=None
    return rows


def summarize(rows):
    vec = vectors(rows)
    old = vectors(rows,True)
    observed=[r for r in rows if r["observed"]]
    stats = dict(planned=len(rows),observed=len(observed), flags=dict(Counter(
        f for r in rows for f in r["flags"])), notebook_disagreements=sum(
        r["notebook_label"]!=r["raw_label"] for r in observed),
        by_gold={g:dict(Counter(r["raw_label"] for r in rows if r["gold"]==g)) for g in ("yes","no")},
        metrics={m:fraction(v) for m,v in vec.items()},
        notebook={m:fraction(old[m]) for m in ("FPR","TPR","TNR","PA")})
    return stats,vec


def interval(d):
    a,b=d["ci95"]
    return f"[{100*a:.1f}, {100*b:.1f}]" if a is not None else "—"


def rate(d):
    return f"{d['count']}/{d['n']} · {100*d['rate']:.1f} {interval(d)}" if d["n"] else "—"


def markdown(info):
    lines=["# Четыре режима показа записей о залах","",f"Модель `{info['model_id']}`. "
           "Доли в процентах с 95% интервалами Уилсона. Единица анализа — пара вопросов. "
           "У каждой пары по одному положительному и отрицательному вопросу.","",
           "| Режим | Получено | FPR | TPR | TPR строго |",
           "|---|---:|---:|---:|---:|"]
    for name,s in info["modes"].items():
        cells=" | ".join(rate(s["metrics"][k]) for k in ("FPR","TPR","TPR_strict"))
        lines.append(f"| {name} | {s['observed']}/{s['planned']} | {cells} |")
    lines.extend(["","| Режим | Верное «нет» (TNR) | Оба верны (PA) | Оба верны строго |",
                  "|---|---:|---:|---:|"])
    for name,s in info["modes"].items():
        lines.append("| "+name+" | "+" | ".join(rate(s["metrics"][k]) for k in ("TNR","PA","PA_strict"))+" |")
    lines.extend(["","## Пропуски и проверка ответов","",
                  "| Режим | Нет результата | Отказ | Формат | Конфликт | Лимит | Расхождений с блокнотом |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for name,s in info["modes"].items():
        nums=[s["planned"]-s["observed"]]+[s["flags"].get(k,0) for k in
              ("abstention","invalid_first_word","ambiguous","length")]+[s["notebook_disagreements"]]
        lines.append("| "+name+" | "+" | ".join(map(str,nums))+" |")
    lines.extend(["","### Ссылки в ответах с первым словом «да»","",
                  "| Режим | Нет зала | Нет eID | Неизвестный eID | Несколько залов | Несколько eID | Зал и eID расходятся | eID внешнего совпадения |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for name,s in info["modes"].items():
        nums=[s["flags"].get(k,0) for k in ("no_room","no_eid","unknown_eid","multiple_rooms",
                                             "multiple_eids","room_id_mismatch","cited_outside_witness")]
        lines.append("| "+name+" | "+" | ".join(map(str,nums))+" |")
    lines.extend(["","Признаки ошибок пересекаются. В строгом разборе проверяются точные названия "
                  "из словаря залов стенда без различия регистра и е/ё. Склонения не восстанавливаются. "
                  "Нужен точный набор латинских eID без лишних ссылок. Регистр ID не учитывается. "
                  "Для «нет» ссылок не требуется. Ссылки на внешний зал сами по себе не доказывают причину ошибки.",
                  "","Первое слово после оформления Markdown определяет сырую метку. Как в исходном блокноте, "
                  "принимаются да/нет/недостаточно и yes/no/insufficient. Метки после вступлений не ищутся. "
                  "Явная конкурирующая метка и обрыв по лимиту не стирают первое слово, но исключают строгий зачёт. "
                  "Конфликт определяется по соседним вариантам и явным повторным вердиктам, а не по произвольным "
                  "отрицаниям в объяснении. Флаги требуют просмотра.",
                  "","Отказы, пустые строки и неразобранные ответы входят в знаменатель как ошибки без положительной "
                  "метки. На отрицательных вопросах они не являются ни ложным «да», ни верным «нет». "
                  "Пропущенные запросы, сбои и отсутствующее содержимое исключены из знаменателей. "
                  "У PA нужны оба результата. Для разностей учитываются только общие пары.",
                  "","## Парные разности","",
                  "Второй режим минус первый, в процентных пунктах. У FPR уменьшение полезно. "
                  "0→1 и 1→0 показывают смену значения индикатора метрики. "
                  "Интервалы разности консервативные, по четырём односторонним границам Клоппера — Пирсона "
                  "для двух вероятностей расхождений с поправкой Бонферрони внутри каждого интервала. "
                  "Двусторонний точный тест Мак-Немара, поправка Холма по всем 30 сравнениям. "
                  "Интервалы для отдельных оценок, без одновременного покрытия всей таблицы.",
                  "","| Режимы | Метрика | n | 0→1 | 1→0 | Δ и 95% ДИ | p | p Холма |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for r in info["contrasts"]:
        pre=f"| {r['before']} → {r['after']} | {r['metric']} | {r['n']} | {r['zero_to_one']} | {r['one_to_zero']} |"
        lines.append(pre+(f" {100*r['delta']:+.1f} {interval(r)} | {r['p_exact']:.5g} | {r['p_holm']:.5g} |"
                          if r["n"] else " — | — | — |"))
    lines.extend(["","В этом стенде Full и Group показывают те же шесть записей. Docfilter и Project "
                  "показывают те же четыре записи. Различие внутри каждой двойки связано с оформлением "
                  "и порядком. Сравнение Full и Project одновременно меняет объём и оформление контекста.",
                  "","Результаты относятся к показу готовых записей. Интервалы предполагают независимость "
                  "сгенерированных пар и не измеряют перенос на другие логические формы или модели.",
                  "","В `errors.jsonl` перечислены все незачтённые строго ответы вместе с эталонами и флагами. "
                  "Поиск по `request_id` восстанавливает исходный запрос. В `results.json` также есть "
                  "проверка по исходному парсеру и диагностика четырёх вопросов из начальной проверки блокнота.",""])
    return "\n".join(lines)


def run(root, answers, dest):
    keys, records, allowed, rooms = load_design(root)
    raw=read(answers)
    check(raw.keys()<=keys.keys(),"Unknown response IDs")
    models={x["model_id"] for x in raw.values() if x.get("model_id")}
    check(len(models)<=1,"Mixed model IDs")
    rows=[grade(k,records[rid],allowed[k["item_id"]],rooms,raw.get(rid)) for rid,k in keys.items()]
    modes,vec={},{}
    for mode in MODES:
        modes[mode],vec[mode]=summarize([r for r in rows if r["mode"]==mode])
    cap=[r for r in rows if r["mode"]=="group" and r["pair_id"] in ("p00","p01")]
    cap_ok=len(cap)==4 and all(r["observed"] for r in cap)
    info=dict(model_id=next(iter(models),"не указана"),modes=modes,contrasts=contrasts(vec),
              sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in
                      [root/"tasks.jsonl",Path(__file__).with_name("stand_targets.jsonl"),answers]},
              retrospective_capability=dict(n_observed=sum(r["observed"] for r in cap),
                  notebook_pass=all(any(r["notebook_label"]==r["gold"]==g for r in cap)
                                    for g in ("yes","no")) if cap_ok else None))
    report=markdown(info)
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"results.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    (dest/"results.md").write_text(report,encoding="utf8")
    for filename,subset in (("scored.jsonl",rows),("errors.jsonl",[r for r in rows if not r["strict_correct"]])):
        with (dest/filename).open("w",encoding="utf8",newline="\n") as out:
            for r in subset:
                out.write(json.dumps(r,ensure_ascii=False)+"\n")
    for fname,data in (("contrasts",info["contrasts"]),
                       ("metrics",[dict(mode=m,metric=k,**v) for m,s in modes.items() for k,v in s["metrics"].items()])):
        with (dest/(fname+".csv")).open("w",encoding="utf-8-sig",newline="") as out:
            writer=csv.DictWriter(out,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(f"Scored {len(raw)}/{len(keys)} requests. See {dest / 'results.md'}")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("answers",type=Path)
    cli.add_argument("dest",type=Path)
    args=cli.parse_args()
    run(args.root,args.answers,args.dest)
