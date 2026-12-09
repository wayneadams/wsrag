from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import yaml

DEFAULT_QUESTIONS = Path(__file__).resolve().parents[2] / "eval" / "questions.yaml"
GATE_HIT5 = 0.90
GATE_MRR = 0.85


@dataclass
class EvalResult:
    questions: int
    hit1: float
    hit5: float
    mrr: float
    phrase5: float
    details: list[dict] = field(default_factory=list)
    generated_at: str = ""

    @property
    def passed(self) -> bool:
        return self.hit5 >= GATE_HIT5 and self.mrr >= GATE_MRR

    def summary(self) -> dict:
        return {
            "generated_at": self.generated_at,
            "questions": self.questions,
            "hit@1": round(self.hit1, 4),
            "hit@5": round(self.hit5, 4),
            "mrr": round(self.mrr, 4),
            "phrase@5": round(self.phrase5, 4),
            "gate": {"hit5": GATE_HIT5, "mrr": GATE_MRR, "passed": self.passed},
            "details": self.details,
        }


def load_questions(path: str | Path | None = None) -> list[dict]:
    resolved = Path(path) if path else DEFAULT_QUESTIONS
    data = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"question set must be a non-empty list: {resolved}")
    required = {"id", "question", "rel", "phrase"}
    seen: set[str] = set()
    for index, item in enumerate(data):
        if not isinstance(item, dict) or not required <= set(item):
            raise ValueError(f"question {index} is missing one of {sorted(required)}")
        if item["id"] in seen:
            raise ValueError(f"duplicate question id: {item['id']}")
        seen.add(item["id"])
    return data


def evaluate(engine, questions: list[dict], limit: int = 5, rerank: bool | None = None) -> EvalResult:
    details: list[dict] = []
    for item in questions:
        result = engine.search(item["question"], limit=limit, rerank=rerank)
        expected_root = item.get("root")
        # rel names one file, or a list of files that each answer the question.
        accepted = {item["rel"]} if isinstance(item["rel"], str) else set(item["rel"])
        path_rank = 0
        phrase_rank = 0
        for rank, match in enumerate(result.matches, start=1):
            matches_path = match["rel"] in accepted and (
                not expected_root or match["root"] == expected_root
            )
            if not matches_path:
                continue
            if path_rank == 0:
                path_rank = rank
            if phrase_rank == 0 and item["phrase"].casefold() in match["text"].casefold():
                phrase_rank = rank
        details.append(
            {
                "id": item["id"],
                "question": item["question"],
                "rel": item["rel"],
                "root": expected_root,
                "phrase": item["phrase"],
                "path_rank": path_rank,
                "phrase_rank": phrase_rank,
                "took_ms": result.took_ms,
            }
        )

    count = len(details)
    hit1 = sum(1 for detail in details if detail["path_rank"] == 1) / count
    hit5 = sum(1 for detail in details if 1 <= detail["path_rank"] <= limit) / count
    mrr = sum((1.0 / detail["path_rank"]) if detail["path_rank"] else 0.0 for detail in details) / count
    phrase5 = sum(1 for detail in details if 1 <= detail["phrase_rank"] <= limit) / count
    return EvalResult(
        questions=count,
        hit1=hit1,
        hit5=hit5,
        mrr=mrr,
        phrase5=phrase5,
        details=details,
        generated_at=datetime.now(UTC).isoformat(),
    )
