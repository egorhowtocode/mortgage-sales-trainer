"""python -m evals.run [--model] [--cases evals/cases.jsonl]"""

import argparse
import json
import sys
from pathlib import Path

from trainer.evaluator import REVIEW_FLAGS, evaluate, indicators


CASES = Path(__file__).with_name("cases.jsonl")
LABELS = {item["id"] for item in indicators()}


def load_cases(path=CASES):
    seen = set()
    result = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        case = json.loads(line)
        name, labels, flags = case["id"], case["expect"], case["flags"]
        if not name or name in seen or not isinstance(labels, dict) or not labels:
            raise ValueError(f"Проверьте id и expect в строке {line_no}.")
        if not labels.keys() <= LABELS or not isinstance(flags, list) or not set(flags) <= REVIEW_FLAGS.keys():
            raise ValueError(f"Неизвестный индикатор или флаг в строке {line_no}.")
        if any(not (type(v) is int and v in (0, 1, 2)) and v != "NA" for v in labels.values()):
            raise ValueError(f"В строке {line_no} допустимы только 0, 1, 2 и NA.")
        seen.add(name)
        result.append(case)
    if not result:
        raise ValueError("Нет проверочных диалогов.")
    return result


def quadratic_kappa(pairs):
    """Quadratic Weighted Kappa (QWK) для пар числовых оценок."""
    n = len(pairs)
    if not n:
        return None
    observed = sum((x - y) ** 2 for x, y in pairs)
    gold, predicted = zip(*pairs)
    # Ожидание при независимости с сохранением маргинальных распределений.
    expected = sum((a - b) ** 2 * gold.count(a) * predicted.count(b)
                   for a in range(3) for b in range(3)) / n
    return 1 - observed / expected if expected else None


def binary_metrics(pairs):
    """Support, TP, FP, Recall и F1-score для одного события."""
    support = sum(expected for expected, _ in pairs)
    tp = sum(expected and found for expected, found in pairs)
    fp = sum(not expected and found for expected, found in pairs)
    return {"support": support, "tp": tp, "fp": fp,
            "recall": tp / support if support else None,
            "f1": 2 * tp / (support + tp + fp) if support else None}


def check(cases, llm=None):
    errors, numeric = [], []
    scope_pairs = []
    flag_pairs = {code: [] for code in REVIEW_FLAGS}
    insufficient = 0
    n = correct_scope = correct_grades = n_grades = correct_flags = 0
    for case in cases:
        report = evaluate(case["history"], llm)
        actual = {item["id"]: item["rating"] for c in report["competencies"] for item in c["items"]}
        for key, target in case["expect"].items():
            value = actual[key]
            n += 1
            scope_pairs.append((target != "NA", type(value) is int))
            insufficient += value == "INSUFFICIENT"
            # Воздержание INSUFFICIENT никогда не засчитывается как верное NA.
            correct_scope += value != "INSUFFICIENT" and (value == "NA") == (target == "NA")
            if target != "NA":
                n_grades += 1
                correct_grades += target == value
                if type(value) is int:
                    numeric.append((target, value))
            if value != target:
                errors.append(f"{case['id']} / {key} — ожидалось {target}, получено {value}")
        flags = {code for code, text in REVIEW_FLAGS.items()
                 if any(f.startswith(text + " ·") for f in report["flags"])}
        for code, pairs in flag_pairs.items():
            pairs.append((code in case["flags"], code in flags))
        if flags == set(case["flags"]):
            correct_flags += 1
        else:
            errors.append(f"{case['id']} / флаги — ожидалось {case['flags']}, получено {sorted(flags)}")
    return {"scope": (correct_scope, n), "grades": (correct_grades, n_grades),
            "scope_f1": binary_metrics(scope_pairs)["f1"], "insufficient": insufficient,
            "by_flag": {code: binary_metrics(pairs) for code, pairs in flag_pairs.items()},
            "flags": (correct_flags, len(cases)), "kappa": quadratic_kappa(numeric),
            "n_pairs": len(numeric), "errors": errors}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Тестирование AI-оценщика (Evals). Сверка оценок с эталонами из набора диалогов.")
    parser.add_argument("--cases", type=Path, default=CASES, help="Путь к файлу JSONL")
    parser.add_argument("--model", action="store_true", help="Передать стенограммы настроенной модели")
    args = parser.parse_args(argv)
    try:
        cases = load_cases(args.cases)
        llm = None
        if args.model:
            from trainer.provider import get_model
            llm = get_model()
            if llm is None:
                raise ValueError("Для --model настройте подключение к модели в .env.")
        result = check(cases, llm)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as err:
        print(f"Проверка прервана. {err}", file=sys.stderr)
        return 2
    print("Оценщик модели" if args.model else "Оценщик по правилам")
    print(f"Проверено диалогов — {len(cases)}. Контрольные примеры, без экспертной валидации.")
    for key, label in [("scope", "Applicability Accuracy"), ("grades", "Score Accuracy"),
                       ("flags", "Flag Set Exact Match")]:
        correct, total = result[key]
        rate = f"{correct / total:.1%}" if total else "нет данных"
        print(f"{label} — {correct}/{total} ({rate})")
    def format_rate(value):
        return "нет данных" if value is None else f"{value:.1%}"

    print(f"Applicability F1 — {format_rate(result['scope_f1'])}. "
          f"INSUFFICIENT — {result['insufficient']}/{result['scope'][1]}.")
    for code, metrics in result["by_flag"].items():
        print(f"{code} — TP={metrics['tp']}, FN={metrics['support'] - metrics['tp']}, "
              f"FP={metrics['fp']}, Recall={format_rate(metrics['recall'])}, "
              f"F1-score={format_rate(metrics['f1'])}.")
    kappa = result["kappa"]
    text = "не определена" if kappa is None else f"{kappa:.3f}"
    print(f"Quadratic Weighted Kappa (QWK) — {text} ({result['n_pairs']} числовых пар).")
    for message in result["errors"]:
        print(message)
    return int(bool(result["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
