"""Offline citation audit for the 72 unique Outside-match requests (Python 3.9+).

python citation_check.py RESPONSES.jsonl NEW_REPORT_DIR [--design PILOT_DIRECTORY]

The directory containing this script is the default design. Only the two pilot
files are needed. Each TSV prompt is checked against the private map. JSON
syntax, response contract, answer label and evidence validity are distinct.
A malformed object can supply a diagnostic first-level label, never credit.
"""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re


LABELS = ("yes", "no", "insufficient")
ARMS = ("full_0", "full_1", "projected")
FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.I | re.S)
EID = re.compile(r"E[a-f0-9]{16}")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def no_duplicates(items):
    obj = dict(items)
    require(len(obj) == len(items), "Duplicate JSON key")
    return obj


def invalid_constant(value):
    raise ValueError("Non-JSON constant: " + value)


def decode(text):
    return json.loads(text, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield decode(line)


def unique_rows(path):
    result = {}
    for row in read_rows(path):
        rid = row["request_id"]
        require(rid not in result, f"Duplicate request {rid} in {path.name}")
        result[rid] = row
    return result


def parse_prompt(prompt):
    """Rebuild complete objects by (context, object_id), never by document."""
    question, table = prompt.split("\n\nЗаписи\n", 1)
    question = question.split("\n\nВопрос\n", 1)[1]
    target = re.search(r"в контексте «([^»]+)»", question).group(1)
    conditions = question.split("? ", 1)[1].rstrip(".").split(", ")
    required = dict(item.split(" = ", 1) for item in conditions)
    require(len(required) == 3, "Not a three-attribute question")
    facts, objects = {}, defaultdict(dict)
    for rec in csv.DictReader(table.splitlines(), delimiter="\t"):
        rid = rec["id"]
        key = (rec["context"], rec["object_id"])
        k, value = rec["values"].split("=", 1)
        require(EID.fullmatch(rid) and rid not in facts and k not in objects[key], "Duplicate/bad ID or value")
        facts[rid] = (key, k, value)
        objects[key][k] = value
    require(objects and all(v.keys() == required.keys() for v in objects.values()), "Incomplete TSV object")
    actual = [key for key, values in objects.items() if values == required]
    hits = {key for key in actual if key[0] == target}
    outside = set(actual) - hits
    require(len(hits) <= 1 and len(outside) <= 1, "Not a unique witness design")
    return dict(target=target, required=required, facts=facts, outside=outside,
                gold="yes" if hits else "no", expected={i for i,(key,_,_) in facts.items() if key in hits})


def design(path):
    prompts = unique_rows(path / "pilot_inputs.jsonl")
    private = defaultdict(list)
    for row in read_rows(path / "pilot_private_map.jsonl"):
        private[row["request_id"]].append(row)
    require(prompts.keys() == private.keys() and len(prompts)==72, "Unexpected pilot or incomplete key")
    result, slots = {}, set()
    for rid, task in prompts.items():
        prompt = task["prompt"]
        require(sha256(prompt.encode()).hexdigest()[:32]==rid, f"Modified input {rid}")
        parsed = parse_prompt(prompt)
        rows = private[rid]
        first = rows[0]
        full = first["mode"] == "full"
        require(first["mode"] in ("full","projected"), "Unexpected mode")
        require(sorted(r["outside"] for r in rows)==([len(parsed["outside"])] if full else [0,1]),
                f"Bad logical map {rid}")
        if not full:
            require(all(key[0]==parsed["target"] for key,_,_ in parsed["facts"].values()),
                    f"External records in projection {rid}")
        for r in rows:
            require(all(r[k]==first[k] for k in ("family","domain","internal_policy","mode","gold"))
                    and r["gold"]==parsed["gold"] and sorted(r["evidence_ids"])==sorted(parsed["expected"])
                    and r["records"]==len(parsed["facts"]) and r["chars"]==len(prompt), f"Oracle mismatch {rid}")
        arm = "full_"+str(first["outside"]) if full else "projected"
        slot = first["family"], first["gold"], arm
        require(slot not in slots, "Repeated family, label and arm")
        slots.add(slot)
        result[rid] = dict(parsed, arm=arm, family=first["family"], domain=first["domain"],
                           internal_policy=first["internal_policy"])
    require(len({s[0] for s in slots})==12, "Expected 12 independent families")
    return result


def diagnostic(text):
    """Conservative salvage for inspection only. Never substitute for JSON.

    A single explicitly quoted answer inside an object is required. Reject
    nested objects, repeated answer keys and prose. Retain only simple flat
    ID lists of quoted strings or bare E... tokens for a separate diagnostic.
    """
    if not text.startswith("{") or text.count("{") != 1 or "}" in text[:-1]:
        return None, None
    if len(re.findall(r"""["']?\banswer\b["']?\s*:""", text, re.I)) != 1:
        return None, None
    label = re.search(r"""(?:\{|,)\s*["']answer["']\s*:\s*["'](yes|no|insufficient)["']\s*(?=[,}]|$)""", text)
    if not label:
        return None, None
    found = re.findall(r"""(?:\{|,)\s*["']evidence_ids["']\s*:\s*\[([^\[\]]*)\]""", text)
    if len(found) != 1:
        return label[1], None
    tokens = [s.strip() for s in found[0].split(",")] if found[0].strip() else []
    if not all(re.fullmatch(r"""(?:E\w+|"E\w+"|'E\w+')""", s) for s in tokens):
        return label[1], None
    return label[1], [s.strip("\"'") for s in tokens]


def inspect_ids(case, ids, label):
    """ID flags may overlap. A single outside ID is not a full outside proof."""
    flags = []
    if not isinstance(ids,list):
        return ["missing_or_nonlist_ids"], []
    if label in ("no","insufficient") and ids:
        flags.append("unexpected_ids")
    if label=="yes" and not ids:
        flags.append("empty_evidence")
    strings = [i for i in ids if isinstance(i,str) and i.strip()]
    if len(strings)!=len(ids):
        flags.append("bad_id_type_or_blank")
    if len(set(strings))!=len(strings):
        flags.append("duplicate_ids")
    unknown = sorted(set(strings)-case["facts"].keys())
    if unknown:
        flags.append("unknown_ids")
    if any(not EID.fullmatch(i) for i in strings):
        flags.append("malformed_ids")
    known = [case["facts"][i] for i in set(strings) if i in case["facts"]]
    contexts = {key[0] for key,_,_ in known}
    objects = defaultdict(set)
    for (ctx,obj),_,_ in known:
        objects[ctx].add(obj)
    if len(contexts)>1:
        flags.append("mixed_contexts")
    if any(len(objs)>1 for objs in objects.values()):
        flags.append("mixed_objects_within_context")
    if contexts-{case["target"]}:
        flags.append("outside_context")
    external = {k for k,_,_ in known} & case["outside"]
    if external:
        flags.append("touches_outside_witness")
        witness_ids = {i for i,(key,_,_) in case["facts"].items() if key in external}
        if witness_ids.issubset(strings):
            flags.append("covers_outside_witness")
            if len(ids)==len(witness_ids):
                flags.append("exact_outside_witness")
    if label=="yes":
        if len(ids)!=3:
            flags.append("wrong_count")
        if any(case["required"][k]!=v for _,k,v in known):
            flags.append("conflicting_values")
        if {k for _,k,v in known if case["required"][k]==v}!=case["required"].keys():
            flags.append("incomplete_support")
        if case["gold"]=="yes":
            if case["expected"]-set(strings):
                flags.append("missing_gold_ids")
            if set(strings)-case["expected"]:
                flags.append("extra_ids")
    return flags, unknown


def score(rid,case,raw):
    out = dict(request_id=rid, **{k:case[k] for k in ("arm","family","internal_policy","domain","gold")},
               expected_ids=sorted(case["expected"]), prediction=None, syntax_valid=False, schema_valid=False,
               diagnostic_label=None, diagnostic_ids=None, diagnostic_flags=[], false_positive=False,
               label_correct=False, verified=False, flags=[], reported_ids=None, unknown_ids=[])
    if raw is None:
        return dict(out,status="missing")
    out.update(finish_reason=raw.get("finish_reason"),content=raw.get("content"))
    if raw.get("error") or (raw.get("http") is not None and not str(raw["http"]).startswith("2")):
        return dict(out,status="transport")
    content=raw.get("content")
    cut=raw.get("finish_reason") in ("length","max_tokens","max_output_tokens")
    if not isinstance(content,str) or not content.strip():
        return dict(out,status="length" if cut else "empty")
    text=content.strip()
    fence=FENCE.fullmatch(text)
    if fence:
        text=fence[1].strip()
    out["fenced"]=bool(fence)
    try:
        obj=decode(text)
    except (ValueError, RecursionError):
        label,ids=diagnostic(text)
        flags=inspect_ids(case,ids,label)[0] if ids is not None else []
        return dict(out,status="length" if cut else "invalid_json",
                    diagnostic_label=label, diagnostic_ids=ids, diagnostic_flags=flags)
    out["syntax_valid"]=True
    if cut:
        return dict(out,status="length")
    if not isinstance(obj,dict) or obj.get("answer") not in LABELS:
        return dict(out,status="invalid_answer")
    label,ids=obj["answer"],obj.get("evidence_ids")
    flags,unknown=inspect_ids(case,ids,label)
    if set(obj)!={"answer","evidence_ids"}:
        flags.append("wrong_fields")
    schema=not set(flags).intersection({"wrong_fields","missing_or_nonlist_ids","duplicate_ids",
                                       "bad_id_type_or_blank","unexpected_ids"})
    correct=label==case["gold"]
    exact=schema and set(ids)==case["expected"]
    fp=label=="yes" and case["gold"]=="no"
    status=("invalid_schema" if not schema else "abstention" if label=="insufficient"
            else "false_positive" if fp else "false_negative" if not correct
            else "wrong_evidence" if not exact else "verified")
    return dict(out,status=status,prediction=label,reported_ids=ids,schema_valid=schema,
                false_positive=fp,label_correct=correct,verified=correct and exact,
                flags=flags,unknown_ids=unknown)


def summary(records):
    labels=Counter(r["prediction"] for r in records if r["prediction"])
    diagnostic_labels=Counter(r["diagnostic_label"] for r in records if r["diagnostic_label"])
    yes=[r for r in records if r["prediction"]=="yes"]
    bad=[r for r in records if r["diagnostic_label"]=="yes"]
    return dict(n=len(records),recognized=sum(labels.values()),labels=dict(labels),
                status=dict(Counter(r["status"] for r in records)),schema_valid=sum(r["schema_valid"] for r in records),
                correct_label=sum(r["label_correct"] for r in records),verified=sum(r["verified"] for r in records),
                false_positives=sum(r["false_positive"] for r in records),
                unverified_yes=sum(not r["verified"] for r in yes),
                yes_id_flags=dict(Counter(f for r in yes for f in r["flags"])),
                diagnostic_labels=dict(diagnostic_labels),
                diagnostic_false_positives=sum(r["gold"]=="no" for r in bad),
                diagnostic_yes_id_flags=dict(Counter(f for r in bad for f in r["diagnostic_flags"])))


def report(info):
    md=["# Проверка ссылок Outside-match", "", f"Модель `{info['model_id']}`. "
        "72 уникальных входа в 12 семействах. Для каждого вопроса Projected одинаков при обоих "
        "значениях внешнего совпадения и учитывается один раз. В каждой строке 12 запросов.",
        "", "| Условие | Эталон | Меток | Схема верна | Верная метка | Строго верно | Ложное yes | Вне зачёта, явное yes |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for key,s in info["groups"].items():
        arm,gold=key.split("/")
        md.append(f"| {arm} | {gold} | {s['recognized']} | {s['schema_valid']} | {s['correct_label']} | "
                  f"{s['verified']} | {s['false_positives']} | {s['diagnostic_labels'].get('yes',0)} |")
    md.extend(["","Full_0 — внешний блок без полного совпадения, Full_1 — с полным совпадением. "
               "Эталон и источники пересчитаны по TSV и сверены с закрытой картой. "
               "В зачёт метки входит явный answer из одного завершённого JSON-объекта с уникальными ключами, "
               "в том числе в одной Markdown-ограде. Ложное yes учитывается независимо от качества ссылок. "
               "Для строгого зачёта нужны ровно два поля, верная метка и точное множество уникальных строковых ID. "
               "Для no список пуст. Порядок ID не важен. Отказ, обрыв, пустой ответ и отсутствие файла не засчитываются.",
               "", "## Формат и отказы", "",
               "| Условие | Нет / сбой | Лимит | Пусто | Ошибка JSON | Нет метки | Ошибка схемы | Отказ в схеме |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for arm,s in info["arms"].items():
        c=Counter(s["status"])
        nums=[c["missing"]+c["transport"]]+[c[k] for k in ("length","empty","invalid_json","invalid_answer","invalid_schema","abstention")]
        md.append("| "+arm+" | "+" | ".join(map(str,nums))+" |")
    for prefix,title in (("","Метки yes из JSON"),("diagnostic_","Явные yes вне зачёта")):
        md.extend(["","## "+title,"",
                   "| Условие | Эталон | yes | Пустой список | Повтор | Чужой ID | Смешаны контексты | Смешаны объекты | Любая ссылка на внешний свидетель | Ровно его три ID |",
                   "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for key,s in info["groups"].items():
            flags=Counter(s[prefix+"yes_id_flags"])
            metrics=["empty_evidence","duplicate_ids","unknown_ids","mixed_contexts",
                     "mixed_objects_within_context","touches_outside_witness","exact_outside_witness"]
            counts=[s[prefix+"labels"].get("yes",0)]+[flags[k] for k in metrics]
            md.append("| "+key.replace("/"," | ")+" | "+" | ".join(map(str,counts))+" |")
    md.extend(["","Диагностический разбор принимает единственную явно записанную строковую метку "
               "в повреждённом объекте. Для анализа ссылок извлекаются только простые списки ID, включая "
               "некавыченные E… . Эти метки и ссылки не попадают в основные результаты. В отчёте указаны "
               "наблюдаемые признаки, а не причины поведения модели. Один ответ может иметь несколько флагов.",
               "", "Чужой ID отсутствует в данном запросе. Смешение объектов требует разных object_id в одном "
               "контексте. Объекты с одним номером в разных контекстах учитываются как смешение контекстов. "
               "«Любая ссылка» означает хотя бы одну запись внешнего полного объекта, «ровно его три ID» требует "
               "все его записи без примесей. В JSON поле covers_outside_witness включает и полное покрытие с лишними ID.",
               "", "Детали всех запросов — в `citation_rows.jsonl`. Счётчики и контрольные суммы — в `citation_summary.json`.",""])
    return "\n".join(md)


def run(root, path, dest):
    keys,raw=design(root),unique_rows(path)
    require(raw.keys()<=keys.keys(),"Unknown responses for this pilot")
    models={r["model_id"] for r in raw.values() if r.get("model_id")}
    require(len(models)<=1,"Mixed models")
    rows=[score(i,c,raw.get(i)) for i,c in keys.items()]
    info=dict(model_id=next(iter(models),"не указана"),files=len(raw),planned=len(keys),
              sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in
                      (root/"pilot_inputs.jsonl",root/"pilot_private_map.jsonl",path)},
              groups={a+"/"+g:summary([r for r in rows if r["arm"]==a and r["gold"]==g])
                      for a in ARMS for g in ("no","yes")},
              arms={a:summary([r for r in rows if r["arm"]==a]) for a in ARMS})
    md=report(info)
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"citation_summary.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    (dest/"citation_report.md").write_text(md,encoding="utf8")
    with (dest/"citation_rows.jsonl").open("w",encoding="utf8",newline="\n") as out:
        for r in rows:
            out.write(json.dumps(r,ensure_ascii=False)+"\n")
    print(f"Read {len(raw)} of {len(keys)} unique responses. See {dest/'citation_report.md'}")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("responses",type=Path)
    cli.add_argument("dest",type=Path)
    cli.add_argument("--design",type=Path,default=Path(__file__).resolve().parent)
    args=cli.parse_args()
    run(args.design,args.responses,args.dest)
