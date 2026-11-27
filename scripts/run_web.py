#!/usr/bin/env python
"""Launch the VulDetect Web workbench (FastAPI + uvicorn).

Defaults to zero-local-model Colab Remote mode (``--backend colab``):
  * 20 curated cases return precomputed real UniXcoder probabilities & line scores.
  * Attach ``--colab-session <name>`` (or ``VULDETECT_COLAB_SESSION``) for live remote
    Colab GPU neural inference on arbitrary C/C++ code.
  * Pass ``--backend local`` only when explicitly opting into local PyTorch weights.

Usage:
    uv run python scripts/run_web.py --host 127.0.0.1 --port 8000 [--reload]
          [--backend colab|local] [--colab-session NAME] [--colab-config PATH]
          [--db data/vuldetect_history.db] [--checkpoint checkpoints/best_detector]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VulDetect 代码漏洞检测 Web 工作台")
    p.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    p.add_argument("--port", type=int, default=8000, help="监听端口（默认 8000）")
    p.add_argument("--reload", action="store_true", help="开发模式：代码变更自动重载")
    p.add_argument(
        "--backend",
        choices=["colab", "local"],
        default=(os.environ.get("VULDETECT_BACKEND") or "colab").strip().lower(),
        help="推理后端：colab（默认，零本地模型，支持 20 例真实缓存 + 远程 Colab GPU）或 local（显式本地加载）",
    )
    p.add_argument(
        "--colab-session",
        default=os.environ.get("VULDETECT_COLAB_SESSION"),
        help="远程 Colab GPU 会话名（对应 VULDETECT_COLAB_SESSION）",
    )
    p.add_argument(
        "--colab-config",
        default=os.environ.get("VULDETECT_COLAB_CONFIG"),
        help="Colab CLI 会话配置文件路径（对应 VULDETECT_COLAB_CONFIG）",
    )
    p.add_argument(
        "--colab-auth",
        choices=["oauth2", "adc"],
        default=os.environ.get("VULDETECT_COLAB_AUTH"),
        help="Colab CLI 鉴权方式（默认跟随 CLI 设置；可选 oauth2 / adc）",
    )
    p.add_argument("--db", default=None, help="SQLite 历史库路径（默认 data/vuldetect_history.db）")
    p.add_argument("--checkpoint", default=None, help="检测模型目录（默认 checkpoints/best_detector）")
    p.add_argument("--device", default="cpu", help="仅 --backend local 时生效的推理设备（默认 cpu）")
    p.add_argument("--log-level", default="info", choices=["critical", "error", "warning", "info", "debug"])
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    os.environ["VULDETECT_BACKEND"] = args.backend
    # Keep host GPU untouched in default colab mode and local cpu mode.
    if args.backend == "colab" or args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["VULDETECT_DEVICE"] = args.device
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if args.colab_session:
        os.environ["VULDETECT_COLAB_SESSION"] = args.colab_session
    if args.colab_config:
        os.environ["VULDETECT_COLAB_CONFIG"] = str(Path(args.colab_config).resolve())
    if args.colab_auth:
        os.environ["VULDETECT_COLAB_AUTH"] = args.colab_auth
    if args.db:
        os.environ["VULDETECT_DB"] = str(Path(args.db).resolve())
    if args.checkpoint:
        os.environ["VULDETECT_CHECKPOINT"] = str(Path(args.checkpoint).resolve())

    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    pp = os.environ.get("PYTHONPATH", "")
    if str(SRC) not in pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = os.pathsep.join(x for x in (str(SRC), pp) if x)

    import uvicorn

    if args.backend == "colab":
        if args.colab_session:
            mode_desc = f"backend=colab, mode=colab_gpu, session={args.colab_session}, local_model=OFF"
        else:
            mode_desc = "backend=colab, mode=demo_cache_preview (20-case real UniXcoder cache + heuristic preview), local_model=OFF"
    else:
        mode_desc = f"backend=local, device={args.device}"

    print(f"[VulDetect] http://{args.host}:{args.port}  ({mode_desc}, docs: /docs)", flush=True)
    uvicorn.run(
        "vuldetect.web.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        reload_dirs=[str(SRC)] if args.reload else None,
        log_level=args.log_level,
        app_dir=str(SRC),
    )


if __name__ == "__main__":
    main()
