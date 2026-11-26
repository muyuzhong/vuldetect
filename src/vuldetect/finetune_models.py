"""End-to-end fine-tuning architectures and long-code tokenization strategies.

Supports:
- Backbones: ``microsoft/codebert-base``, ``microsoft/graphcodebert-base``, ``microsoft/unixcoder-base``
- Truncation / encoding strategies:
  1. ``head``: Head-512 standard truncation
  2. ``head_tail``: Head+Tail (first half + last half code tokens within 512 budget)
  3. ``sliding_window``: Hierarchical overlapping sliding windows (up to 3 x 512, stride 256)
     aggregated via Gated Attention Pooling (Ilse et al., ICML 2018).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, PreTrainedTokenizerBase


def is_unixcoder_backbone(model_name_or_path: str, config: Any | None = None) -> bool:
    """Detect whether the backbone is UniXcoder (which uses ``<encoder-only>`` prefix)."""
    if "unixcoder" in str(model_name_or_path).lower():
        return True
    if config is not None and getattr(config, "vocab_size", None) == 51416 and getattr(config, "type_vocab_size", None) == 10:
        return True
    return False


def get_special_affixes(
    tokenizer: PreTrainedTokenizerBase,
    model_name_or_path: str = "",
    unixcoder_mode: bool = True,
) -> tuple[list[int], list[int]]:
    """Return ``(prefix_ids, suffix_ids)`` for wrapping raw code subword tokens.

    For UniXcoder in encoder-only mode, official pre-training prepends
    ``[<s>, <encoder-only>, </s>]`` (token IDs ``[0, 6, 2]``) and appends ``[</s>]`` (``[2]``).
    For CodeBERT and GraphCodeBERT, standard RoBERTa affixes ``[<s>]`` and ``[</s>]`` are used.
    """
    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 0
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 2

    if unixcoder_mode and is_unixcoder_backbone(model_name_or_path):
        enc_id = tokenizer.convert_tokens_to_ids("<encoder-only>")
        if enc_id is not None and enc_id != tokenizer.unk_token_id:
            return [int(cls_id), int(enc_id), int(sep_id)], [int(sep_id)]

    return [int(cls_id)], [int(sep_id)]


@dataclass
class EncodedFunction:
    """Container for tokenized function inputs across single-chunk or multi-chunk modes."""

    input_ids: list[int] | list[list[int]]
    attention_mask: list[int] | list[list[int]]
    chunk_mask: list[int] | None
    full_token_len: int
    offsets: list[tuple[int, int]] | list[list[tuple[int, int]]] | None = None


def encode_function_code(
    code: str,
    tokenizer: PreTrainedTokenizerBase,
    strategy: str = "head",
    max_length: int = 512,
    stride: int = 256,
    max_chunks: int = 3,
    model_name_or_path: str = "",
    unixcoder_mode: bool = True,
    pad_to_max_length: bool = True,
    return_offsets: bool = False,
) -> EncodedFunction:
    """Encode a C/C++ function under ``head``, ``head_tail``, or ``sliding_window`` strategy.

    ``full_token_len`` is always ``len(raw_code_tokens) + 2``, matching standard
    ``len(tokenizer.encode(code, add_special_tokens=True))`` used in dataset statistics.
    """
    if not isinstance(code, str):
        code = "" if code is None else str(code)

    prefix_ids, suffix_ids = get_special_affixes(
        tokenizer=tokenizer,
        model_name_or_path=model_name_or_path,
        unixcoder_mode=unixcoder_mode,
    )
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1)
    code_budget = max_length - len(prefix_ids) - len(suffix_ids)
    if code_budget <= 4:
        raise ValueError(f"max_length={max_length} is too small for special affixes.")

    use_offsets = bool(return_offsets and getattr(tokenizer, "is_fast", False))
    enc = tokenizer(
        code,
        add_special_tokens=False,
        truncation=False,
        return_attention_mask=False,
        return_offsets_mapping=use_offsets,
    )
    raw_ids: list[int] = list(enc["input_ids"])
    raw_offsets: list[tuple[int, int]] | None = (
        [(int(s), int(e)) for s, e in enc["offset_mapping"]] if use_offsets else None
    )
    full_token_len = len(raw_ids) + 2

    def _wrap_and_pad(
        sub_ids: list[int],
        sub_offsets: list[tuple[int, int]] | None,
    ) -> tuple[list[int], list[int], list[tuple[int, int]] | None]:
        seq_ids = prefix_ids + sub_ids + suffix_ids
        seq_mask = [1] * len(seq_ids)
        seq_offs: list[tuple[int, int]] | None = None
        if sub_offsets is not None:
            seq_offs = ([(0, 0)] * len(prefix_ids)) + sub_offsets + ([(0, 0)] * len(suffix_ids))

        if pad_to_max_length and len(seq_ids) < max_length:
            pad_len = max_length - len(seq_ids)
            seq_ids = seq_ids + [pad_id] * pad_len
            seq_mask = seq_mask + [0] * pad_len
            if seq_offs is not None:
                seq_offs = seq_offs + [(0, 0)] * pad_len
        return seq_ids, seq_mask, seq_offs

    strategy_norm = strategy.lower().strip()
    if strategy_norm in ("head", "head-512", "head_512"):
        kept_ids = raw_ids[:code_budget]
        kept_offs = raw_offsets[:code_budget] if raw_offsets is not None else None
        seq_ids, seq_mask, seq_offs = _wrap_and_pad(kept_ids, kept_offs)
        return EncodedFunction(
            input_ids=seq_ids,
            attention_mask=seq_mask,
            chunk_mask=None,
            full_token_len=full_token_len,
            offsets=seq_offs,
        )

    if strategy_norm in ("head_tail", "head+tail", "head-tail"):
        if len(raw_ids) <= code_budget:
            kept_ids = raw_ids
            kept_offs = raw_offsets
        else:
            head_k = code_budget // 2
            tail_k = code_budget - head_k
            kept_ids = raw_ids[:head_k] + raw_ids[-tail_k:]
            kept_offs = (
                raw_offsets[:head_k] + raw_offsets[-tail_k:]
                if raw_offsets is not None
                else None
            )
        seq_ids, seq_mask, seq_offs = _wrap_and_pad(kept_ids, kept_offs)
        return EncodedFunction(
            input_ids=seq_ids,
            attention_mask=seq_mask,
            chunk_mask=None,
            full_token_len=full_token_len,
            offsets=seq_offs,
        )

    if strategy_norm in ("sliding_window", "sliding", "hierarchical"):
        chunk_ids_list: list[list[int]] = []
        chunk_mask_list: list[list[int]] = []
        valid_chunks: list[int] = []
        chunk_offs_list: list[list[tuple[int, int]]] | None = [] if raw_offsets is not None else None

        n_raw = len(raw_ids)
        prev_end = 0
        for c in range(max_chunks):
            start = c * stride
            if c == 0 or (start < n_raw and prev_end < n_raw):
                end = min(start + code_budget, n_raw)
                sub_ids = raw_ids[start:end]
                sub_offs = raw_offsets[start:end] if raw_offsets is not None else None
                c_ids, c_mask, c_offs = _wrap_and_pad(sub_ids, sub_offs)
                chunk_ids_list.append(c_ids)
                chunk_mask_list.append(c_mask)
                valid_chunks.append(1)
                if chunk_offs_list is not None and c_offs is not None:
                    chunk_offs_list.append(c_offs)
                prev_end = end
            else:
                # Pad inactive chunk slot with a valid dummy [CLS, SEP, PAD...] to avoid NaN in softmax
                c_ids, c_mask, c_offs = _wrap_and_pad([], [] if raw_offsets is not None else None)
                chunk_ids_list.append(c_ids)
                chunk_mask_list.append(c_mask)
                valid_chunks.append(0)
                if chunk_offs_list is not None and c_offs is not None:
                    chunk_offs_list.append(c_offs)

        return EncodedFunction(
            input_ids=chunk_ids_list,
            attention_mask=chunk_mask_list,
            chunk_mask=valid_chunks,
            full_token_len=full_token_len,
            offsets=chunk_offs_list,
        )

    raise ValueError(f"Unsupported encoding strategy: {strategy!r}")


def masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Compute attention-masked mean pooling over sequence tokens ``(B, L, D) -> (B, D)``."""
    mask_expanded = attention_mask.unsqueeze(-1).to(dtype=last_hidden_state.dtype)
    summed = (last_hidden_state * mask_expanded).sum(dim=1)
    counts = mask_expanded.sum(dim=1).clamp(min=1e-6)
    return summed / counts


class VulnMLPHead(nn.Module):
    """Two-layer MLP classification head (768 -> 256 -> 2) with GELU and Dropout."""

    def __init__(
        self,
        hidden_size: int = 768,
        intermediate_size: int = 256,
        dropout: float = 0.1,
        num_labels: int = 2,
    ) -> None:
        super().__init__()
        self.dropout1 = nn.Dropout(dropout)
        self.dense = nn.Linear(hidden_size, intermediate_size)
        self.act = nn.GELU()
        self.dropout2 = nn.Dropout(dropout)
        self.out_proj = nn.Linear(intermediate_size, num_labels)

        nn.init.normal_(self.dense.weight, std=0.02)
        nn.init.zeros_(self.dense.bias)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        x = self.dropout1(pooled)
        x = self.dense(x)
        x = self.act(x)
        x = self.dropout2(x)
        return self.out_proj(x)


class GatedAttentionChunkPooler(nn.Module):
    """Gated Attention Pooling (Ilse et al., ICML 2018) across overlapping code chunks.

    When a sample has only 1 valid chunk (``chunk_mask = [1, 0, 0]``), softmax over masked
    scores yields weight ``1.0`` on chunk 0, preserving single-chunk semantics identically.
    """

    def __init__(self, hidden_size: int = 768, attn_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj_v = nn.Linear(hidden_size, attn_dim)
        self.proj_u = nn.Linear(hidden_size, attn_dim)
        self.dropout = nn.Dropout(dropout)
        self.score_proj = nn.Linear(attn_dim, 1, bias=False)

        for layer in (self.proj_v, self.proj_u, self.score_proj):
            nn.init.normal_(layer.weight, std=0.02)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(
        self,
        chunk_embeddings: torch.Tensor,
        chunk_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool ``chunk_embeddings`` ``(B, C, D)`` using ``chunk_mask`` ``(B, C)``.

        Returns ``(bag_embedding, chunk_weights)`` with shapes ``(B, D)`` and ``(B, C)``.
        """
        v = torch.tanh(self.proj_v(chunk_embeddings))
        u = torch.sigmoid(self.proj_u(chunk_embeddings))
        scores = self.score_proj(self.dropout(v * u)).squeeze(-1)  # (B, C)
        scores = scores.masked_fill(chunk_mask == 0, -1e4)
        weights = torch.softmax(scores, dim=-1)  # (B, C)
        pooled = torch.bmm(weights.unsqueeze(1), chunk_embeddings).squeeze(1)  # (B, D)
        return pooled, weights


class CodeDefectDetector(nn.Module):
    """Unified end-to-end fine-tuning vulnerability detector.

    Supports both single-window sequences ``(B, L)`` (for ``head`` and ``head_tail``) and
    multi-chunk sequences ``(B, C, L)`` (for ``sliding_window`` with gated attention pooling).
    """

    def __init__(
        self,
        backbone_name_or_path: str,
        pooling: str = "mean",
        hierarchical: bool = False,
        classifier_hidden_size: int = 256,
        dropout: float = 0.1,
        attn_implementation: str | None = None,
    ) -> None:
        super().__init__()
        self.backbone_name_or_path = str(backbone_name_or_path)
        self.pooling = pooling
        self.hierarchical = bool(hierarchical)

        config = AutoConfig.from_pretrained(backbone_name_or_path)
        # Ensure clean encoder loading without unused MLM/Pooler warnings where applicable
        load_kwargs: dict[str, Any] = {"config": config}
        if attn_implementation is not None:
            load_kwargs["attn_implementation"] = attn_implementation

        self.encoder = AutoModel.from_pretrained(
            backbone_name_or_path,
            add_pooling_layer=False,
            **load_kwargs,
        )
        hidden_size = int(config.hidden_size)
        self.hidden_size = hidden_size

        self.chunk_pooler: GatedAttentionChunkPooler | None = (
            GatedAttentionChunkPooler(hidden_size=hidden_size, attn_dim=classifier_hidden_size, dropout=dropout)
            if self.hierarchical
            else None
        )
        self.classifier = VulnMLPHead(
            hidden_size=hidden_size,
            intermediate_size=classifier_hidden_size,
            dropout=dropout,
            num_labels=2,
        )

    def pool_sequence(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "cls":
            return last_hidden_state[:, 0, :]
        return masked_mean_pool(last_hidden_state, attention_mask)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        chunk_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        class_weights: torch.Tensor | None = None,
        output_attentions: bool = False,
    ) -> dict[str, Any]:
        if input_ids.dim() == 3:
            # Multi-chunk input: (B, C, L)
            bsz, n_chunks, seq_len = input_ids.shape
            if chunk_mask is None:
                chunk_mask = torch.ones((bsz, n_chunks), dtype=torch.long, device=input_ids.device)

            flat_ids = input_ids.view(bsz * n_chunks, seq_len)
            flat_mask = attention_mask.view(bsz * n_chunks, seq_len)
            flat_cmask = chunk_mask.view(bsz * n_chunks)

            if not output_attentions and bool((flat_cmask == 0).any()):
                # Encode only active chunks (chunk_mask == 1) to avoid wasted Transformer FLOPs
                active_idx = flat_cmask.nonzero(as_tuple=True)[0]
                act_ids = flat_ids.index_select(0, active_idx)
                act_mask = flat_mask.index_select(0, active_idx)
                max_len = min(seq_len, max(8, ((int(act_mask.sum(dim=1).max().item()) + 7) // 8) * 8))
                enc_out = self.encoder(
                    input_ids=act_ids[:, :max_len],
                    attention_mask=act_mask[:, :max_len],
                    output_attentions=False,
                    return_dict=True,
                )
                act_pooled = self.pool_sequence(enc_out.last_hidden_state, act_mask[:, :max_len])
                flat_pooled = torch.zeros(
                    (bsz * n_chunks, self.hidden_size),
                    dtype=act_pooled.dtype,
                    device=act_pooled.device,
                )
                flat_pooled.index_copy_(0, active_idx, act_pooled)
            else:
                max_len = (
                    seq_len
                    if output_attentions
                    else min(seq_len, max(8, ((int(flat_mask.sum(dim=1).max().item()) + 7) // 8) * 8))
                )
                enc_out = self.encoder(
                    input_ids=flat_ids[:, :max_len],
                    attention_mask=flat_mask[:, :max_len],
                    output_attentions=output_attentions,
                    return_dict=True,
                )
                flat_pooled = self.pool_sequence(enc_out.last_hidden_state, flat_mask[:, :max_len])

            chunk_embs = flat_pooled.view(bsz, n_chunks, self.hidden_size)

            if self.chunk_pooler is not None:
                doc_emb, chunk_weights = self.chunk_pooler(chunk_embs, chunk_mask)
            else:
                # Fallback masked mean over valid chunks
                cm = chunk_mask.unsqueeze(-1).to(dtype=chunk_embs.dtype)
                doc_emb = (chunk_embs * cm).sum(dim=1) / cm.sum(dim=1).clamp(min=1.0)
                chunk_weights = chunk_mask.to(dtype=chunk_embs.dtype) / chunk_mask.sum(dim=1, keepdim=True).clamp(min=1)

            logits = self.classifier(doc_emb)
            probs = F.softmax(logits, dim=-1)
            result: dict[str, Any] = {
                "logits": logits,
                "probs": probs,
                "chunk_weights": chunk_weights,
            }
            if output_attentions and enc_out.attentions is not None:
                # Average attention across layers reshaped to (B, C, H, L, L) for LineVul-style attribution
                mean_att = torch.stack(list(enc_out.attentions), dim=0).mean(dim=0)
                num_heads = mean_att.size(1)
                result["last_layer_attention"] = mean_att.view(bsz, n_chunks, num_heads, seq_len, seq_len)
        else:
            # Standard 2D input: (B, L)
            seq_len = input_ids.size(1)
            max_len = (
                seq_len
                if output_attentions
                else min(seq_len, max(8, ((int(attention_mask.sum(dim=1).max().item()) + 7) // 8) * 8))
            )
            enc_out = self.encoder(
                input_ids=input_ids[:, :max_len],
                attention_mask=attention_mask[:, :max_len],
                output_attentions=output_attentions,
                return_dict=True,
            )
            doc_emb = self.pool_sequence(enc_out.last_hidden_state, attention_mask[:, :max_len])
            logits = self.classifier(doc_emb)
            probs = F.softmax(logits, dim=-1)
            result = {
                "logits": logits,
                "probs": probs,
            }
            if output_attentions and enc_out.attentions is not None:
                result["last_layer_attention"] = torch.stack(list(enc_out.attentions), dim=0).mean(dim=0)

        if labels is not None:
            loss_fn = nn.CrossEntropyLoss(weight=class_weights)
            result["loss"] = loss_fn(logits, labels.long())

        return result
