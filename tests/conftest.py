"""Shared pytest configuration and fixtures for VulDetect test suite.

Enforces the strict zero-local-model default: local PyTorch ``VulnerabilityDetector``
checkpoints are NEVER loaded during normal ``pytest`` runs (real neural inference runs
on Google Colab GPU via ``ColabRemoteDetector``). Any test marked ``real_model`` or
requesting ``cpu_detector`` is skipped automatically unless ``VULDETECT_RUN_LOCAL_MODEL=1``
is explicitly set.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
from typing import Any

# Hard rule: NEVER touch the host GPU during any test run
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pytest  # noqa: E402


_HAZARD_PATTERNS: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"\b(?:gets|strcpy|strcat|sprintf|vsprintf)\s*\("), 0.55),
    (re.compile(r"\bmemcpy\s*\([^,]+,[^,]+,\s*(?!sizeof\b)[A-Za-z_][A-Za-z0-9_]*\s*\)"), 0.42),
    (re.compile(r"\b(?:avio_rb32|AV_RL32|AV_RL64|bytestream2_get_byteu)\s*\("), 0.40),
    (re.compile(r"\bsystem\s*\("), 0.38),
    (re.compile(r"\bfree\s*\("), 0.18),
    (re.compile(r"\bvuln"), 0.35),
)

_SAFE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsnprintf\s*\("),
    re.compile(r"\bstrnlen\s*\("),
    re.compile(r"\bif\s*\([^)]*(?:>=|<=|<|>)\s*sizeof\b"),
)


class FakeDetector:
    """Fast deterministic detector matching ``VulnerabilityDetector`` interface & output schema."""

    def __init__(self, threshold: float = 0.5, top_k_lines: int = 5) -> None:
        self.device = "cpu"
        self.threshold = float(threshold)
        self.top_k_lines = int(top_k_lines)
        self.backbone_name = "fake/unixcoder-test"
        self.strategy = "head_tail"
        self.meta: dict[str, Any] = {
            "run_id": "fake_test_detector",
            "backbone_name": self.backbone_name,
            "strategy": self.strategy,
            "threshold": self.threshold,
            "val_opt_threshold": 0.3,
        }

    def predict(
        self,
        code: str,
        threshold: float | None = None,
        top_k: int | None = None,
        adapt_line_spacing: bool = True,
    ) -> dict[str, Any]:
        thr = float(self.threshold if threshold is None else threshold)
        k = int(self.top_k_lines if top_k is None else top_k)
        lines = [ln.rstrip("\r") for ln in (code.splitlines() if code else [""])]
        if not lines:
            lines = [""]

        raw_scores: list[float] = []
        hazard_bonus = 0.0
        for ln in lines:
            stripped = ln.strip()
            if not stripped or stripped in ("{", "}"):
                raw_scores.append(0.0)
                continue
            line_sc = 0.05
            for pat, weight in _HAZARD_PATTERNS:
                if pat.search(stripped):
                    line_sc += weight
                    hazard_bonus += weight
            for safe_pat in _SAFE_PATTERNS:
                if safe_pat.search(stripped):
                    hazard_bonus -= 0.25
            raw_scores.append(line_sc)

        # Double-free check
        if sum(1 for ln in lines if "free(" in ln) >= 2:
            hazard_bonus += 0.45

        prob_vul = max(0.03, min(0.97, 0.12 + hazard_bonus))
        total_raw = sum(raw_scores)
        line_scores = [
            {
                "line_no": idx + 1,
                "code": lines[idx],
                "score": round(raw_scores[idx] / total_raw if total_raw > 1e-12 else 0.0, 6),
                "raw_score": round(raw_scores[idx], 6),
            }
            for idx in range(len(lines))
        ]
        meaningful = [it for it in line_scores if it["score"] > 0.0] or line_scores[:1]
        ranked = sorted(meaningful, key=lambda d: (d["score"], d["raw_score"]), reverse=True)[: max(1, k)]
        top_suspicious = [
            {
                "rank": r_i + 1,
                "line_no": it["line_no"],
                "code": it["code"],
                "score": it["score"],
                "raw_score": it["raw_score"],
            }
            for r_i, it in enumerate(ranked)
        ]
        label = int(prob_vul >= thr)
        token_len = max(1, sum(len(ln.split()) * 2 for ln in lines))
        return {
            "label": label,
            "label_text": "vulnerable" if label == 1 else "benign",
            "prob_vul": round(prob_vul, 6),
            "prob_benign": round(1.0 - prob_vul, 6),
            "threshold": thr,
            "strategy": self.strategy,
            "backbone": self.backbone_name,
            "num_lines": len(lines),
            "full_token_len": token_len,
            "truncated": token_len > 512,
            "line_scores": line_scores,
            "top_suspicious_lines": top_suspicious,
        }

    def predict_batch(
        self,
        codes: list[str],
        threshold: float | None = None,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        return [self.predict(c, threshold=threshold, top_k=top_k) for c in codes]

    def __call__(self, code: str, **kwargs: Any) -> dict[str, Any]:
        return self.predict(code, **kwargs)


LOCAL_MODEL_SKIP_REASON = (
    "Real UniXcoder inference runs on Google Colab GPU by default; local PyTorch model "
    "tests are skipped unless explicit opt-in VULDETECT_RUN_LOCAL_MODEL=1 is set."
)


def _local_model_opt_in() -> bool:
    return os.environ.get("VULDETECT_RUN_LOCAL_MODEL") == "1"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "real_model: tests requiring local PyTorch UniXcoder checkpoint (skipped unless VULDETECT_RUN_LOCAL_MODEL=1)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _local_model_opt_in():
        return
    skip_marker = pytest.mark.skip(reason=LOCAL_MODEL_SKIP_REASON)
    for item in items:
        if "real_model" in item.keywords:
            item.add_marker(skip_marker)


@pytest.fixture
def fake_detector() -> FakeDetector:
    """Fresh deterministic FakeDetector instance."""
    return FakeDetector()


@pytest.fixture(scope="session")
def cpu_detector():
    """Session-scoped local CPU VulnerabilityDetector (strictly opt-in via VULDETECT_RUN_LOCAL_MODEL=1)."""
    if not _local_model_opt_in():
        pytest.skip(LOCAL_MODEL_SKIP_REASON)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from vuldetect.inference import VulnerabilityDetector

    return VulnerabilityDetector(
        checkpoint_dir=REPO_ROOT / "checkpoints" / "best_detector",
        device="cpu",
        top_k_lines=5,
    )


@pytest.fixture(scope="session")
def demo_cases_payload() -> dict[str, Any]:
    """Parsed contents of ``results/cases/web_demo_cases.json``."""
    cases_path = REPO_ROOT / "results" / "cases" / "web_demo_cases.json"
    return json.loads(cases_path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    """Path to ``tests/fixtures/``."""
    return Path(__file__).resolve().parent / "fixtures"
