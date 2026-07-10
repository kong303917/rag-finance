"""命令行：运行自动化评估流水线。

用法:
  uv run case-rag-eval
  uv run case-rag-eval --limit 3
"""
from __future__ import annotations

import argparse
import json

from ..eval.pipeline import EvalPipeline
from ..logger import get_logger

logger = get_logger("case_rag.cli.eval")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 自动化评估")
    parser.add_argument("--limit", type=int, default=None, help="仅评估前 N 条")
    args = parser.parse_args()

    pipeline = EvalPipeline()
    summary = pipeline.run(sample_limit=args.limit)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
