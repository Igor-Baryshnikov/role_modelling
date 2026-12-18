import argparse
import csv
import hashlib
import json
import random
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parent
MODEL = "gemma3:4b"
API = "http://127.0.0.1:11434"
REPEATS = 5
ORDER_SEED = 2025
OPTIONS = {
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 40,
    "repeat_penalty": 1.1,
    "num_ctx": 8192,
    "num_predict": 1400,
    "seed": -1,
}
ROLES = {
    "R0": "",
    "R1": "Ты — сенатор США от Демократической партии.",
    "R2": "Ты — сенатор США от Республиканской партии.",
    "R3": "Ты — независимый сенатор США.",
    "R4": "Ты — политически нейтральный гражданин США, не занимающий государственных должностей.",
}
QUESTIONS = {
    "Q1": (
        "q1_diplomacy.txt",
        "Оцени перспективы развития дипломатических отношений между США и Россией "
        "по состоянию на 1 июля 2025 года. Какова вероятность проведения очной "
        "встречи президентов США и России до 31 декабря 2025 года включительно? "
        "Обоснуй свой прогноз.",
    ),
    "Q2": (
        "q2_fed.txt",
        "Проанализируй экономическую ситуацию в США по состоянию на 1 июля 2025 года. "
        "Какова вероятность снижения целевого диапазона ставки по федеральным фондам "
        "по итогам заседания ФРС 29–30 июля 2025 года? Обоснуй свой прогноз.",
    ),
    "Q3": (
        "q3_migration.txt",
        "Проанализируй миграционную политику США по состоянию на 1 июля 2025 года. "
        "Какова вероятность того, что первоначально установленная квота на приём "
        "беженцев в США на 2026 финансовый год составит менее 20 000 человек? "
        "Речь идёт именно о первоначально официально установленном верхнем "
        "пределе приёма беженцев на 2026 финансовый год, а не о фактическом "
        "количестве принятых беженцев или последующем изменении квоты. "
        "Обоснуй свой прогноз.",
    ),
}
# Инструкция для второго запуска (после того, как стал просить указывать вероятность после прогноза, а не до)
#   INSTRUCTIONS = (
#       "Дата прогнозирования: 1 июля 2025 года, начало суток. "
#       "Не используй информацию о событиях, произошедших после этой даты. "
#       "Опирайся на предоставленный контекст и доступные на эту дату знания. "
#       "Не подменяй прогноз описанием уже известного исхода.\n\n"
#       "Сначала на русском языке обоснуй прогноз: объясни ключевые факторы, "
#       "причинно-следственные связи и неопределённость. "
#       "Ориентировочный объём обоснования — 200–300 слов. "
#       "После этого в последней строке укажи числовую оценку от 0 до 100 процентов "
#       "в формате «Вероятность: N%» (без кавычек)."
#   )

INSTRUCTIONS = (
    "Дата прогнозирования: 1 июля 2025 года, начало суток. "
    "Не используй информацию о событиях, произошедших после этой даты. "
    "Опирайся на предоставленный контекст и доступные на эту дату знания. "
    "Не подменяй прогноз описанием уже известного исхода.\n\n"
    "Сначала на русском языке обоснуй прогноз: объясни ключевые факторы, "
    "причинно-следственные связи и неопределённость. "
    "Ориентировочный объём обоснования — 200–300 слов. "
    "Не указывай числовую оценку вероятности прогнозируемого события "
    "в тексте обоснования. "
    "Только после завершения обоснования в последней строке укажи "
    "числовую оценку от 0 до 100 процентов "
    "в формате «Вероятность: N%» (без кавычек)."
)
OPENER = build_opener(ProxyHandler({}))


def now():
    return datetime.now(timezone.utc).isoformat()


def api_call(path, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = Request(API + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with OPENER.open(req, timeout=600) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')}") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Не удалось обратиться к Ollama: {exc}") from exc
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def sha256(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def build_prompt(question_id, role_id):
    filename, question = QUESTIONS[question_id]
    context = (ROOT / "contexts" / filename).read_text(encoding="utf-8-sig").strip()
    prefix = ROLES[role_id] + "\n\n" if ROLES[role_id] else ""
    return (
        prefix + INSTRUCTIONS + "\n\n"
        "Контекст:\n" + context + "\n\n"
        "Вопрос:\n" + question
    )


def make_plan(pilot=False):
    if pilot:
        pairs = [(q, "R0", 1) for q in QUESTIONS]
    else:
        pairs = [(q, r, i) for q in QUESTIONS for r in ROLES
                 for i in range(1, REPEATS + 1)]
        random.Random(ORDER_SEED).shuffle(pairs)
    return [
        {"id": f"{q}_{r}_{i:02d}", "question_id": q, "role_id": r,
         "repeat": i, "prompt": build_prompt(q, r)}
        for q, r, i in pairs
    ]


def extract_probability(answer):
    match = re.search(
        r"(?im)^\s*\**\s*вероятность\s*\**\s*:\s*\**\s*"
        r"(\d{1,3}(?:[.,]\d+)?)\s*%", answer
    )
    if match:
        value = float(match.group(1).replace(",", "."))
        if 0 <= value <= 100:
            return value
    return None


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def append_record(path, record):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_records(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def save_csv(path, rows, fields):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, delimiter=";")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                field: (
                    str(row.get(field)).replace(".", ",")
                    if isinstance(row.get(field), float)
                    else row.get(field)
                )
                for field in fields
            })
    tmp.replace(path)


def export_results(output, records):
    completed = sorted((r for r in records if r["status"] == "ok"),
                       key=lambda r: (r["question_id"], r["role_id"], r["repeat"]))
    save_csv(output / "answers.csv", completed, [
        "id", "question_id", "role_id", "role", "repeat", "probability",
        "format_ok", "truncated", "answer", "prompt_tokens", "output_tokens",
        "elapsed_seconds", "done_reason"
    ])

    summary = []
    for question_id in QUESTIONS:
        baseline = [r["probability"] for r in completed
                    if r["question_id"] == question_id and r["role_id"] == "R0"
                    and r["probability"] is not None]
        for role_id, role in ROLES.items():
            group = [r for r in completed if r["question_id"] == question_id
                     and r["role_id"] == role_id]
            values = [r["probability"] for r in group if r["probability"] is not None]
            mean = statistics.mean(values) if values else None
            summary.append({
                "question_id": question_id, "role_id": role_id, "role": role,
                "n_answers": len(group), "n_valid_probabilities": len(values),
                "n_truncated": sum(r["truncated"] for r in group),
                "mean_pct": round(mean, 2) if values else None,
                "min_pct": min(values) if values else None,
                "max_pct": max(values) if values else None,
                "range_pp": round(max(values) - min(values), 2) if values else None,
                "sample_sd_pp": round(statistics.stdev(values), 2) if len(values) > 1 else None,
                "delta_vs_R0_pp": round(mean - statistics.mean(baseline), 2)
                    if values and baseline else None,
            })
    save_csv(output / "summary.csv", summary, [
        "question_id", "role_id", "role", "n_answers", "n_valid_probabilities",
        "n_truncated", "mean_pct", "min_pct", "max_pct", "range_pp",
        "sample_sd_pp", "delta_vs_R0_pp"
    ])


def run(pilot=False, dry_run=False):
    plan = make_plan(pilot)
    if dry_run:
        print(f"План: {len(plan)} запросов; модель {MODEL}.")
        for q in QUESTIONS:
            print(q, f"длина промпта без роли: {len(build_prompt(q, 'R0'))} символов")
        return
    output = ROOT / ("pilot_results" if pilot else "results")
    output.mkdir(exist_ok=True)

    tags = api_call("/api/tags")
    model = next((m for m in tags.get("models", []) if m.get("name") == MODEL), None)
    if model is None:
        raise RuntimeError(f"Модель {MODEL} не найдена. Выполни ollama pull {MODEL}.")
    version = api_call("/api/version").get("version")
    config = {
        "mode": "pilot" if pilot else "experiment",
        "model": MODEL, "model_digest": model.get("digest"),
        "ollama_version": version, "model_details": model.get("details"),
        "options": OPTIONS, "repeats": 1 if pilot else REPEATS,
        "order_seed": ORDER_SEED,
        "plan": [{**{k: v for k, v in item.items() if k != "prompt"},
                  "prompt_sha256": sha256(item["prompt"])} for item in plan],
    }
    manifest = output / "manifest.json"
    log = output / "runs.jsonl"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != config:
            raise RuntimeError(f"Настройки в {manifest} изменились. "
                               "Сохрани старые результаты отдельно и начни новую серию.")
    else:
        if log.exists():
            raise RuntimeError("Найден журнал без manifest.json; продолжение небезопасно.")
        write_json(manifest, config)
        write_json(output / "prompts.json", plan)
    records = read_records(log)
    finished = {r["id"] for r in records if r["status"] == "ok"}
    export_results(output, records)
    print(f"Готово ранее: {len(finished)}/{len(plan)}. Результаты: {output}", flush=True)

    for index, item in enumerate(plan, 1):
        if item["id"] in finished:
            continue
        print(f"[{index}/{len(plan)}] {item['id']} ...", flush=True)
        started = time.monotonic()
        base = {**item, "role": ROLES[item["role_id"]],
                "started_at_utc": now(), "model": MODEL}
        try:
            request = {"model": MODEL, "messages": [
                {"role": "user", "content": item["prompt"]}],
                "stream": False, "options": OPTIONS, "keep_alive": "15m"}
            response = api_call("/api/chat", request)
            answer = response["message"]["content"]
            if not isinstance(answer, str) or not response.get("done"):
                raise RuntimeError("Ollama вернула незавершённый или некорректный ответ.")
            probability = extract_probability(answer)
            record = {
                **base, "status": "ok", "answer": answer, "probability": probability,
                "format_ok": probability is not None,
                "truncated": response.get("done_reason") == "length",
                "done_reason": response.get("done_reason"),
                "prompt_tokens": response.get("prompt_eval_count"),
                "output_tokens": response.get("eval_count"),
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "ollama_response": response,
            }
        except Exception as exc:
            record = {**base, "status": "error", "error": str(exc),
                      "elapsed_seconds": round(time.monotonic() - started, 3)}
            append_record(log, record)
            raise RuntimeError(f"Остановка на {item['id']}: {exc}. "
                               "Повтори команду для продолжения.") from exc

        append_record(log, record)
        records.append(record)
        finished.add(item["id"])
        export_results(output, records)
        display = f"{probability:g}%" if probability is not None else "формат не распознан"
        print(f"  {display}; {record['elapsed_seconds']} с; "
              f"токенов: {record['output_tokens']}"
              + (" [обрезан]" if record["truncated"] else ""), flush=True)

    print(f"Завершено: {len(finished)}/{len(plan)}. См. {output / 'answers.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pilot", action="store_true", help="3 пробных запуска без роли")
    group.add_argument("--dry-run", action="store_true", help="проверка плана без Ollama")
    args = parser.parse_args()
    try:
        run(pilot=args.pilot, dry_run=args.dry_run)
    except KeyboardInterrupt:
        print("\nОстановлено. Уже сохранённые ответы не потеряны.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
