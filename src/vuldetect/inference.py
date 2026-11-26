"""Production inference and LineVul-style line-level attention attribution module.

Loads ``checkpoints/best_detector/`` (automatically preferring local base weights in
``models/<backbone>`` when present, and falling back to HuggingFace Hub IDs) on CPU or CUDA.

Returns structured predictions with line-by-line attention scores ready for the FastAPI
Web vulnerability detection interface and thesis case studies:
    {
        "label": int,
        "label_text": str,
        "prob_vul": float,
        "prob_benign": float,
        "threshold": float,
        "line_scores": [{"line_no": int, "code": str, "score": float, "raw_score": float}, ...],
        "top_suspicious_lines": [{"rank": int, "line_no": int, "code": str, "score": float}, ...],
    }
"""

from __future__ import annotations

from bisect import bisect_right
import json
import math
from pathlib import Path
import re
from typing import Any

import torch
from transformers import AutoTokenizer

from .finetune_models import CodeDefectDetector, encode_function_code


_TRIVIAL_LINE_RE = re.compile(
    r"^\s*(?:[\{\}\(\)\[\];,]+|//.*|/\*.*\*/|\*.*|\*/|#\s*(?:endif|else|pragma)\b.*)?\s*$"
)
_HAS_IDENT_OR_OP_RE = re.compile(r"[A-Za-z0-9_]")


def _find_project_root(start: Path | None = None) -> Path:
    """Locate repository root containing ``models/`` or ``pyproject.toml``."""
    cur = (start or Path(__file__).resolve()).resolve()
    if cur.is_file():
        cur = cur.parent
    for parent in [cur, *cur.parents]:
        if (parent / "pyproject.toml").exists() or (parent / "RESOURCES.md").exists():
            return parent
    return Path.cwd()


def resolve_backbone_source(
    backbone_name: str,
    local_backbone_subdir: str | None = None,
    base_model_dir: str | Path | None = None,
    project_root: Path | None = None,
) -> str:
    """Resolve local ``models/<name>`` directory when available, else return HF model ID."""
    root = project_root or _find_project_root()
    candidates: list[Path] = []
    if base_model_dir is not None:
        candidates.append(Path(base_model_dir))
    if local_backbone_subdir:
        p = Path(local_backbone_subdir)
        candidates.append(p if p.is_absolute() else root / p)
    short_name = Path(backbone_name).name
    candidates.append(root / "models" / short_name)

    for cand in candidates:
        if cand.is_dir() and (cand / "config.json").exists():
            return str(cand)
    return backbone_name


def _compute_line_spans(code: str) -> tuple[list[str], list[int]]:
    """Split ``code`` into lines and return ``(lines_without_newline, line_start_char_offsets)``."""
    if not code:
        return [""], [0]
    raw_lines = code.splitlines(keepends=True)
    clean_lines = [ln.rstrip("\r\n") for ln in raw_lines]
    starts: list[int] = []
    pos = 0
    for ln in raw_lines:
        starts.append(pos)
        pos += len(ln)
    return clean_lines, starts


def is_devign_double_spaced(code: str) -> bool:
    """Detect whether ``code`` already uses Devign's doubled ``\\n\\n`` line spacing."""
    lines = code.splitlines()
    if len(lines) < 4:
        return "\n\n" in code
    odd_lines = lines[1::2]
    empty_odd = sum(1 for ln in odd_lines if ln.strip() == "")
    return empty_odd >= 0.8 * len(odd_lines)


def adapt_code_to_devign_spacing(code: str) -> tuple[str, list[int] | None]:
    """Adapt normal single-spaced C/C++ code to Devign's ``\\n\\n`` line-break convention.

    In raw Devign (CodeXGLUE), 100% of benign functions have ``\\n\\n`` line breaks while
    ~5.6% of vulnerable functions use single ``\\n`` breaks. Joining non-empty lines with
    ``\\n\\n`` eliminates that spurious formatting shortcut while recording exact original
    0-based line indices ``orig_line_map[m]`` for adapted line ``2 * m``.
    """
    if not code or is_devign_double_spaced(code):
        return code, None
    orig_lines = [ln.rstrip("\r") for ln in code.splitlines()]
    non_empty = [(idx, ln) for idx, ln in enumerate(orig_lines) if ln.strip() != ""]
    if not non_empty:
        return code, None
    adapted = "\n\n".join(ln for _, ln in non_empty) + "\n"
    orig_map = [idx for idx, _ in non_empty]
    return adapted, orig_map


def _is_meaningful_code_line(line_text: str) -> bool:
    """Return True if ``line_text`` is non-empty and not just braces or comments."""
    stripped = line_text.strip()
    if not stripped:
        return False
    if _TRIVIAL_LINE_RE.match(stripped):
        return False
    return bool(_HAS_IDENT_OR_OP_RE.search(stripped))


def _token_importance_from_attention(
    last_attn_2d: torch.Tensor,
    valid_mask_1d: torch.Tensor,
    offsets: list[tuple[int, int]],
) -> torch.Tensor:
    """Aggregate multi-head attention ``(H, L, L)`` into 1D token scores ``(L,)``.

    Uses LineVul-style code-to-code incoming attention across layers while zeroing out
    special affix tokens (offset ``(0, 0)``), padding tokens, and self-attention diagonal
    entries so boundary positional bias near ``<s>`` / ``</s>`` does not inflate line 1 or ``return``.
    """
    head_mean = last_attn_2d.float().mean(dim=0).clone()  # (L, L)
    head_mean.fill_diagonal_(0.0)

    code_tok_mask = (
        torch.tensor(
            [1.0 if (e > s) else 0.0 for (s, e) in offsets],
            dtype=head_mean.dtype,
            device=head_mean.device,
        )
        * valid_mask_1d.float()
    )
    masked_att = head_mean * code_tok_mask.unsqueeze(1) * code_tok_mask.unsqueeze(0)
    scores = masked_att.sum(dim=0)
    total = scores.sum()
    if total > 1e-12:
        scores = scores / total
    return scores


def align_tokens_to_lines(
    code: str,
    token_offsets_per_chunk: list[list[tuple[int, int]]],
    token_scores_per_chunk: list[list[float]],
    chunk_weights: list[float] | None = None,
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Project subword token attention scores onto 1-indexed source code lines.

    Uses exact character offsets from the fast tokenizer and length-regularized
    aggregation (``sum / sqrt(num_tokens)``) per line so neither 1-token braces
    nor overly verbose benign declarations distort line rankings.
    """
    lines, line_starts = _compute_line_spans(code)
    n_lines = len(lines)
    if chunk_weights is None:
        chunk_weights = [1.0 / max(len(token_offsets_per_chunk), 1)] * len(token_offsets_per_chunk)

    # Deduplicate overlapping chunks by tracking max weighted score per character span
    span_best_score: dict[tuple[int, int], float] = {}
    for c_idx, (offs, t_scores) in enumerate(zip(token_offsets_per_chunk, token_scores_per_chunk)):
        w = float(chunk_weights[c_idx])
        if w <= 1e-8:
            continue
        for (s, e), sc in zip(offs, t_scores):
            if e <= s or sc <= 0.0:
                continue
            frag = code[s:e]
            if not frag or frag.strip() == "":
                continue
            weighted = w * float(sc)
            key = (s, e)
            if weighted > span_best_score.get(key, 0.0):
                span_best_score[key] = weighted

    line_token_scores: list[list[float]] = [[] for _ in range(n_lines)]
    for (s, e), sc in span_best_score.items():
        mid = (s + max(s, e - 1)) // 2
        line_idx = max(0, min(n_lines - 1, bisect_right(line_starts, mid) - 1))
        frag = code[s:e]
        # Downweight standalone punctuation-only tokens slightly relative to identifiers/calls
        factor = 1.0 if _HAS_IDENT_OR_OP_RE.search(frag) else 0.35
        line_token_scores[line_idx].append(sc * factor)

    raw_line_scores: list[float] = []
    for idx, t_list in enumerate(line_token_scores):
        if not t_list or not lines[idx].strip():
            raw_line_scores.append(0.0)
            continue
        # Length-regularized sum: sum(scores) / sqrt(count) balances multi-token statements
        reg_score = sum(t_list) / math.sqrt(len(t_list))
        if not _is_meaningful_code_line(lines[idx]):
            reg_score *= 0.15
        elif idx == 0 and n_lines >= 4 and ";" not in lines[0]:
            # Mild structural discount on function signature prototype so body sinks rank cleanly
            reg_score *= 0.65
        raw_line_scores.append(reg_score)

    total_raw = sum(raw_line_scores)
    norm_scores = [
        (r / total_raw if total_raw > 1e-12 else 0.0)
        for r in raw_line_scores
    ]

    line_scores: list[dict[str, Any]] = [
        {
            "line_no": idx + 1,
            "code": lines[idx],
            "score": round(float(norm_scores[idx]), 6),
            "raw_score": round(float(raw_line_scores[idx]), 6),
        }
        for idx in range(n_lines)
    ]

    meaningful_candidates = [
        item for item in line_scores if _is_meaningful_code_line(item["code"]) and item["score"] > 0.0
    ]
    if not meaningful_candidates:
        meaningful_candidates = [item for item in line_scores if item["code"].strip()]

    ranked = sorted(
        meaningful_candidates,
        key=lambda d: (d["score"], d["raw_score"]),
        reverse=True,
    )[: max(1, top_k)]

    top_suspicious_lines = [
        {
            "rank": rank_idx + 1,
            "line_no": item["line_no"],
            "code": item["code"],
            "score": item["score"],
            "raw_score": item["raw_score"],
        }
        for rank_idx, item in enumerate(ranked)
    ]
    return line_scores, top_suspicious_lines


class VulnerabilityDetector:
    """Reusable C/C++ function vulnerability detector with line-level attention attribution."""

    def __init__(
        self,
        checkpoint_dir: str | Path = "checkpoints/best_detector",
        base_model_dir: str | Path | None = None,
        device: str | torch.device | None = None,
        top_k_lines: int = 5,
    ) -> None:
        self.project_root = _find_project_root()
        ckpt_path = Path(checkpoint_dir)
        if not ckpt_path.is_absolute() and not ckpt_path.exists():
            ckpt_path = self.project_root / ckpt_path
        self.checkpoint_dir = ckpt_path

        config_path = self.checkpoint_dir / "config.json"
        weights_path = self.checkpoint_dir / "model.pt"
        if not config_path.exists():
            raise FileNotFoundError(f"Detector config not found at {config_path}")
        if not weights_path.exists():
            raise FileNotFoundError(f"Detector weights not found at {weights_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            self.meta: dict[str, Any] = json.load(f)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.backbone_name: str = self.meta.get("backbone_name", "microsoft/unixcoder-base")
        self.strategy: str = self.meta.get("strategy", "head")
        self.max_length: int = int(self.meta.get("max_length", 512))
        self.stride: int = int(self.meta.get("stride", 256))
        self.max_chunks: int = int(self.meta.get("max_chunks", 3))
        self.unixcoder_mode: bool = bool(self.meta.get("unixcoder_mode", True))
        self.threshold: float = float(self.meta.get("threshold", 0.5))
        self.top_k_lines: int = int(top_k_lines)

        resolved_source = resolve_backbone_source(
            backbone_name=self.backbone_name,
            local_backbone_subdir=self.meta.get("local_backbone_subdir"),
            base_model_dir=base_model_dir,
            project_root=self.project_root,
        )
        self.resolved_backbone_source = resolved_source

        self.tokenizer = AutoTokenizer.from_pretrained(resolved_source, use_fast=True)
        hierarchical = self.strategy.lower() in ("sliding_window", "sliding", "hierarchical")

        # Force attn_implementation="eager" so output_attentions=True always returns weights
        self.model = CodeDefectDetector(
            backbone_name_or_path=resolved_source,
            pooling=self.meta.get("pooling", "mean"),
            hierarchical=hierarchical,
            classifier_hidden_size=int(self.meta.get("classifier_hidden_size", 256)),
            dropout=float(self.meta.get("dropout", 0.1)),
            attn_implementation="eager",
        )

        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        if isinstance(state_dict, dict) and "state_dict" in state_dict and isinstance(state_dict["state_dict"], dict):
            state_dict = state_dict["state_dict"]
        # Cast saved FP16/BF16 weights cleanly to FP32 before moving to target device
        clean_sd = {
            k: (v.float() if torch.is_floating_point(v) else v)
            for k, v in state_dict.items()
        }
        missing, unexpected = self.model.load_state_dict(clean_sd, strict=False)
        # Ignore harmless position_ids buffer differences across transformers versions
        real_missing = [k for k in missing if "position_ids" not in k]
        if real_missing:
            raise RuntimeError(f"Missing model parameters when loading {weights_path}: {real_missing}")
        if unexpected:
            real_unexp = [k for k in unexpected if "position_ids" not in k]
            if real_unexp:
                raise RuntimeError(f"Unexpected model parameters in {weights_path}: {real_unexp}")

        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(
        self,
        code: str,
        threshold: float | None = None,
        top_k: int | None = None,
        adapt_line_spacing: bool = True,
    ) -> dict[str, Any]:
        """Predict vulnerability probability and line-level attention scores for one C/C++ function."""
        thr = float(self.threshold if threshold is None else threshold)
        k_lines = int(self.top_k_lines if top_k is None else top_k)

        eval_code, orig_line_map = (
            adapt_code_to_devign_spacing(code) if adapt_line_spacing else (code, None)
        )

        enc = encode_function_code(
            code=eval_code,
            tokenizer=self.tokenizer,
            strategy=self.strategy,
            max_length=self.max_length,
            stride=self.stride,
            max_chunks=self.max_chunks,
            model_name_or_path=self.backbone_name,
            unixcoder_mode=self.unixcoder_mode,
            pad_to_max_length=False if self.chunk_mode is False else True,
            return_offsets=True,
        )

        if enc.chunk_mask is not None:
            ids_t = torch.tensor([enc.input_ids], dtype=torch.long, device=self.device)
            mask_t = torch.tensor([enc.attention_mask], dtype=torch.long, device=self.device)
            cmask_t = torch.tensor([enc.chunk_mask], dtype=torch.long, device=self.device)

            out = self.model(
                input_ids=ids_t,
                attention_mask=mask_t,
                chunk_mask=cmask_t,
                output_attentions=True,
            )
            prob_vul = float(out["probs"][0, 1].item())
            c_weights = out["chunk_weights"][0].detach().cpu().tolist()
            last_att = out["last_layer_attention"][0]  # (C, H, L, L)

            offsets_per_chunk = enc.offsets if isinstance(enc.offsets, list) else []
            scores_per_chunk: list[list[float]] = []
            for c_idx in range(last_att.size(0)):
                if enc.chunk_mask[c_idx] == 0:
                    scores_per_chunk.append([0.0] * last_att.size(-1))
                    continue
                t_sc = _token_importance_from_attention(
                    last_attn_2d=last_att[c_idx],
                    valid_mask_1d=mask_t[0, c_idx],
                    offsets=offsets_per_chunk[c_idx],  # type: ignore[arg-type]
                )
                scores_per_chunk.append(t_sc.detach().cpu().tolist())

            max_covered = self.stride * (self.max_chunks - 1) + (self.max_length - 4)
            truncated = enc.full_token_len > max_covered
        else:
            ids_t = torch.tensor([enc.input_ids], dtype=torch.long, device=self.device)
            mask_t = torch.tensor([enc.attention_mask], dtype=torch.long, device=self.device)

            out = self.model(
                input_ids=ids_t,
                attention_mask=mask_t,
                output_attentions=True,
            )
            prob_vul = float(out["probs"][0, 1].item())
            last_att_single = out["last_layer_attention"][0]  # (H, L, L)
            single_offsets: list[tuple[int, int]] = enc.offsets or [(0, 0)] * ids_t.size(1)  # type: ignore[assignment]
            t_sc = _token_importance_from_attention(
                last_attn_2d=last_att_single,
                valid_mask_1d=mask_t[0],
                offsets=single_offsets,
            )
            offsets_per_chunk = [single_offsets]
            scores_per_chunk = [t_sc.detach().cpu().tolist()]
            c_weights = [1.0]
            truncated = enc.full_token_len > self.max_length

        adapted_line_scores, _ = align_tokens_to_lines(
            code=eval_code,
            token_offsets_per_chunk=offsets_per_chunk,  # type: ignore[arg-type]
            token_scores_per_chunk=scores_per_chunk,
            chunk_weights=c_weights,
            top_k=k_lines,
        )

        if orig_line_map is not None:
            orig_lines, _ = _compute_line_spans(code)
            remapped_raw = [0.0] * len(orig_lines)
            for m_idx, orig_idx in enumerate(orig_line_map):
                adapt_idx = 2 * m_idx
                if adapt_idx < len(adapted_line_scores) and orig_idx < len(remapped_raw):
                    remapped_raw[orig_idx] = float(adapted_line_scores[adapt_idx]["raw_score"])
            tot_r = sum(remapped_raw)
            line_scores = [
                {
                    "line_no": idx + 1,
                    "code": orig_lines[idx],
                    "score": round(remapped_raw[idx] / tot_r if tot_r > 1e-12 else 0.0, 6),
                    "raw_score": round(remapped_raw[idx], 6),
                }
                for idx in range(len(orig_lines))
            ]
            meaningful = [
                it for it in line_scores if _is_meaningful_code_line(it["code"]) and it["score"] > 0.0
            ]
            if not meaningful:
                meaningful = [it for it in line_scores if it["code"].strip()]
            ranked = sorted(meaningful, key=lambda d: (d["score"], d["raw_score"]), reverse=True)[: max(1, k_lines)]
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
        else:
            line_scores, top_suspicious = align_tokens_to_lines(
                code=code,
                token_offsets_per_chunk=offsets_per_chunk,  # type: ignore[arg-type]
                token_scores_per_chunk=scores_per_chunk,
                chunk_weights=c_weights,
                top_k=k_lines,
            )

        label = int(prob_vul >= thr)
        return {
            "label": label,
            "label_text": "vulnerable" if label == 1 else "benign",
            "prob_vul": round(prob_vul, 6),
            "prob_benign": round(1.0 - prob_vul, 6),
            "threshold": thr,
            "strategy": self.strategy,
            "backbone": self.backbone_name,
            "num_lines": len(line_scores),
            "full_token_len": int(enc.full_token_len),
            "truncated": bool(truncated),
            "line_scores": line_scores,
            "top_suspicious_lines": top_suspicious,
        }

    @property
    def chunk_mode(self) -> bool:
        return self.strategy.lower() in ("sliding_window", "sliding", "hierarchical")

    def predict_batch(
        self,
        codes: list[str],
        threshold: float | None = None,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run prediction + line-level attribution over a list of C/C++ functions."""
        return [self.predict(c, threshold=threshold, top_k=top_k) for c in codes]

    def __call__(self, code: str, **kwargs: Any) -> dict[str, Any]:
        return self.predict(code, **kwargs)


_DEFAULT_DETECTOR_CACHE: dict[tuple[str, str], VulnerabilityDetector] = {}


def load_detector(
    checkpoint_dir: str | Path = "checkpoints/best_detector",
    device: str | None = None,
    top_k_lines: int = 5,
    base_model_dir: str | Path | None = None,
) -> VulnerabilityDetector:
    """Load (and cache by path+device) a ``VulnerabilityDetector`` instance."""
    dev_str = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    key = (str(checkpoint_dir), dev_str)
    if key not in _DEFAULT_DETECTOR_CACHE:
        _DEFAULT_DETECTOR_CACHE[key] = VulnerabilityDetector(
            checkpoint_dir=checkpoint_dir,
            base_model_dir=base_model_dir,
            device=dev_str,
            top_k_lines=top_k_lines,
        )
    return _DEFAULT_DETECTOR_CACHE[key]


def predict_vulnerability(
    code: str,
    checkpoint_dir: str | Path = "checkpoints/best_detector",
    device: str | None = None,
    threshold: float | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """One-call convenience API for function vulnerability detection + line attribution."""
    detector = load_detector(checkpoint_dir=checkpoint_dir, device=device, top_k_lines=top_k)
    return detector.predict(code, threshold=threshold, top_k=top_k)
