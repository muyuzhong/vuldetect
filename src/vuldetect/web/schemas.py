"""Pydantic request models for the VulDetect REST API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_CODE_CHARS = 400_000
MAX_DIFF_CHARS = 2_000_000


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore")


class DetectRequest(_Base):
    code: str = Field(..., min_length=1, max_length=MAX_CODE_CHARS)
    threshold: float | None = Field(None, ge=0.0, le=1.0)
    top_k: int = Field(5, ge=1, le=50)
    title: str | None = Field(None, max_length=200)
    source: Literal["editor", "demo", "upload", "cli", "api"] = "editor"
    save: bool = True


class ScanFileRequest(_Base):
    filename: str = Field("snippet.c", min_length=1, max_length=255)
    content: str = Field(..., min_length=1, max_length=MAX_CODE_CHARS * 5)
    threshold: float | None = Field(None, ge=0.0, le=1.0)
    top_k: int = Field(5, ge=1, le=50)
    save: bool = True


class DiffRequest(_Base):
    diff: str = Field(..., min_length=1, max_length=MAX_DIFF_CHARS)
    threshold: float | None = Field(None, ge=0.0, le=1.0)
    top_k: int = Field(5, ge=1, le=50)
    title: str | None = Field(None, max_length=200)
    save: bool = True


class CompareRequest(_Base):
    code_before: str = Field(..., min_length=1, max_length=MAX_CODE_CHARS)
    code_after: str = Field(..., min_length=1, max_length=MAX_CODE_CHARS)
    threshold: float | None = Field(None, ge=0.0, le=1.0)
    top_k: int = Field(5, ge=1, le=50)
    title: str | None = Field(None, max_length=200)
    save: bool = True


class LLMOverride(_Base):
    """Per-request LLM runtime config. Overrides env; never persisted, logged or echoed."""

    api_key: str | None = Field(None, max_length=1000)
    base_url: str | None = Field(None, max_length=500)
    model: str | None = Field(None, max_length=200)


class ExplainRequest(_Base):
    code: str = Field(..., min_length=1, max_length=MAX_CODE_CHARS)
    detection: dict[str, Any] | None = None
    mode: Literal["auto", "llm", "fallback"] = "auto"
    llm: LLMOverride | None = None
    history_id: int | None = None
    threshold: float | None = Field(None, ge=0.0, le=1.0)
    top_k: int = Field(5, ge=1, le=50)
