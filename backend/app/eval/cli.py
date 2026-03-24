from __future__ import annotations

import argparse
import asyncio
import datetime as dt
from pathlib import Path
from typing import Any, List

from langchain_openai import OpenAIEmbeddings

from app.core.config import settings
from app.core.llm import get_llm
from app.eval.collector import collect_samples
from app.eval.io import load_jsonl, load_questions_jsonl, write_jsonl
from app.eval.ragas_runner import evaluate_with_ragas
from app.eval.reporting import (
    build_summary,
    merge_scores_into_samples,
    summary_to_markdown,
    write_json,
    write_markdown,
)


def _ensure_api_key() -> None:
    if not (settings.ALIYUN_API_KEY or "").strip():
        raise ValueError(
            "ALIYUN_API_KEY is required for RAGAS evaluation (LLM + embeddings). "
            "Set it in backend/.env or environment variables."
        )


def _parse_metrics(value: str) -> list[Any]:
    """
    Maps a comma-separated metrics list to ragas metric objects.

    First phase (no reference/ground_truth):
    - faithfulness
    - answer_relevancy
    """
    # ragas 0.x exposes these metrics as pre-initialised objects under `ragas.metrics`.
    # They are deprecated upstream but still the simplest path for LangChain wrapper usage.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=DeprecationWarning)
        from ragas.metrics import answer_relevancy, faithfulness

    mapping = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "answer-relevancy": answer_relevancy,
        "answerrelevancy": answer_relevancy,
    }

    names = [n.strip().lower() for n in str(value or "").split(",") if n.strip()]
    if not names:
        names = ["faithfulness", "answer_relevancy"]

    out = []
    missing = []
    for n in names:
        m = mapping.get(n)
        if m is None:
            missing.append(n)
            continue
        out.append(m)

    if missing:
        raise ValueError(f"Unknown/unsupported metrics: {', '.join(missing)}")
    return out


def _default_out_dir(base: str | None = None) -> Path:
    base_dir = Path(base) if base else Path("evals") / "reports"
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return base_dir / ts


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="economyagent-eval")
    sub = p.add_subparsers(dest="command", required=True)

    collect = sub.add_parser("collect", help="Run the agent on questions and save samples.jsonl")
    collect.add_argument("--dataset", type=str, required=True, help="Path to questions.jsonl")
    collect.add_argument("--out-dir", type=str, default="", help="Output dir (default: evals/reports/<ts>)")
    collect.add_argument("--max-items", type=int, default=0, help="Max questions to run (0 = unlimited)")
    collect.add_argument("--concurrency", type=int, default=1, help="Concurrent agent runs")

    ev = sub.add_parser("evaluate", help="Run RAGAS on a collected samples.jsonl")
    ev.add_argument("--samples", type=str, required=True, help="Path to samples.jsonl")
    ev.add_argument("--out-dir", type=str, default="", help="Output dir (default: evals/reports/<ts>)")
    ev.add_argument(
        "--judge-model",
        type=str,
        default="qwen3.5-flash",
        help="DashScope chat model for evaluation/judging",
    )
    ev.add_argument(
        "--metrics",
        type=str,
        default="faithfulness,answer_relevancy",
        help="Comma-separated metrics (phase-1 defaults)",
    )
    ev.add_argument("--batch-size", type=int, default=8, help="RAGAS batch size (best-effort)")
    ev.add_argument(
        "--timeout-s",
        type=int,
        default=180,
        help="Per-metric timeout in seconds (also used as request timeout for DashScope)",
    )
    ev.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Max concurrent evaluation jobs (reduce if you hit timeouts/rate limits)",
    )
    ev.add_argument(
        "--max-contexts",
        type=int,
        default=5,
        help="Max retrieved contexts per sample passed to RAGAS (0 = keep all)",
    )
    ev.add_argument(
        "--max-context-chars",
        type=int,
        default=4000,
        help="Truncate each context to this many chars before RAGAS (0 = no truncation)",
    )
    ev.add_argument(
        "--max-answer-chars",
        type=int,
        default=4000,
        help="Truncate answer to this many chars before RAGAS (0 = no truncation)",
    )

    run = sub.add_parser("run", help="Collect + evaluate in one command")
    run.add_argument("--dataset", type=str, required=True, help="Path to questions.jsonl")
    run.add_argument("--out-dir", type=str, default="", help="Output dir (default: evals/reports/<ts>)")
    run.add_argument("--max-items", type=int, default=0, help="Max questions to run (0 = unlimited)")
    run.add_argument("--concurrency", type=int, default=1, help="Concurrent agent runs")
    run.add_argument(
        "--judge-model",
        type=str,
        default="qwen3.5-flash",
        help="DashScope chat model for evaluation/judging",
    )
    run.add_argument(
        "--metrics",
        type=str,
        default="faithfulness,answer_relevancy",
        help="Comma-separated metrics (phase-1 defaults)",
    )
    run.add_argument("--batch-size", type=int, default=8, help="RAGAS batch size (best-effort)")
    run.add_argument(
        "--timeout-s",
        type=int,
        default=180,
        help="Per-metric timeout in seconds (also used as request timeout for DashScope)",
    )
    run.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Max concurrent evaluation jobs (reduce if you hit timeouts/rate limits)",
    )
    run.add_argument(
        "--max-contexts",
        type=int,
        default=5,
        help="Max retrieved contexts per sample passed to RAGAS (0 = keep all)",
    )
    run.add_argument(
        "--max-context-chars",
        type=int,
        default=4000,
        help="Truncate each context to this many chars before RAGAS (0 = no truncation)",
    )
    run.add_argument(
        "--max-answer-chars",
        type=int,
        default=4000,
        help="Truncate answer to this many chars before RAGAS (0 = no truncation)",
    )

    return p


async def _cmd_collect(args) -> dict[str, Any]:
    questions = load_questions_jsonl(args.dataset)
    samples = await collect_samples(
        questions,
        max_items=int(args.max_items),
        concurrency=int(args.concurrency),
    )

    out_dir = Path(args.out_dir) if str(args.out_dir or "").strip() else _default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_path = out_dir / "samples.jsonl"
    write_jsonl(samples_path, samples)
    return {"out_dir": str(out_dir), "samples_path": str(samples_path), "num_samples": len(samples)}


async def _cmd_evaluate(args) -> dict[str, Any]:
    _ensure_api_key()

    from ragas.run_config import RunConfig

    samples_all = load_jsonl(args.samples)
    # Filter out failed/empty samples.
    samples = [
        s
        for s in samples_all
        if isinstance(s, dict)
        and str(s.get("question") or "").strip()
        and str(s.get("answer") or "").strip()
        and isinstance(s.get("contexts"), list)
        and len(s.get("contexts") or []) > 0
    ]

    metrics = _parse_metrics(args.metrics)
    timeout_s = int(getattr(args, "timeout_s", 180) or 180)
    workers = int(getattr(args, "workers", 4) or 4)
    rc = RunConfig(timeout=timeout_s, max_workers=max(1, workers))

    llm = get_llm(
        temperature=0.0,
        model=str(args.judge_model or "").strip() or None,
        timeout=float(timeout_s),
        max_retries=1,
        use_responses_api=False,
        # Disable thinking for evaluation to reduce latency and avoid provider restrictions
        # around multi-completion generation used by some metrics.
        extra_body={"enable_thinking": False},
    )
    embeddings = OpenAIEmbeddings(
        model=settings.EMBEDDINGS_MODEL,
        api_key=settings.ALIYUN_API_KEY,
        base_url=settings.DASHSCOPE_BASE_URL,
        # DashScope OpenAI-compatible embeddings endpoint may not accept token arrays.
        # Disable length-safety tokenization so we always send raw strings.
        check_embedding_ctx_length=False,
        # DashScope embeddings endpoint commonly enforces a small max batch size.
        chunk_size=10,
        timeout=float(timeout_s),
    )

    result = evaluate_with_ragas(
        samples=samples,
        llm=llm,
        embeddings=embeddings,
        metrics=metrics,
        run_config=rc,
        batch_size=int(args.batch_size) if int(args.batch_size or 0) > 0 else None,
        max_contexts=(
            int(getattr(args, "max_contexts", 0) or 0)
            if int(getattr(args, "max_contexts", 0) or 0) > 0
            else None
        ),
        max_context_chars=(
            int(getattr(args, "max_context_chars", 0) or 0)
            if int(getattr(args, "max_context_chars", 0) or 0) > 0
            else None
        ),
        max_response_chars=(
            int(getattr(args, "max_answer_chars", 0) or 0)
            if int(getattr(args, "max_answer_chars", 0) or 0) > 0
            else None
        ),
    )

    out_dir = Path(args.out_dir) if str(args.out_dir or "").strip() else _default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    scores = list(getattr(result, "scores", []) or [])
    merged = merge_scores_into_samples(samples, scores)
    summary = build_summary(scores)

    write_json(out_dir / "summary.json", summary)
    write_markdown(out_dir / "summary.md", summary_to_markdown(summary))
    write_jsonl(out_dir / "per_sample.jsonl", merged)

    return {
        "out_dir": str(out_dir),
        "num_samples_total": len(samples_all),
        "num_samples_evaluated": len(samples),
        "metrics": [getattr(m, "name", str(m)) for m in metrics],
    }


async def _cmd_run(args) -> dict[str, Any]:
    # Use one shared out_dir for collect + evaluate.
    out_dir = Path(args.out_dir) if str(args.out_dir or "").strip() else _default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    collect_args = argparse.Namespace(
        dataset=args.dataset,
        out_dir=str(out_dir),
        max_items=int(args.max_items),
        concurrency=int(args.concurrency),
    )
    collect_out = await _cmd_collect(collect_args)

    eval_args = argparse.Namespace(
        samples=str(out_dir / "samples.jsonl"),
        out_dir=str(out_dir),
        judge_model=str(args.judge_model),
        metrics=str(args.metrics),
        batch_size=int(args.batch_size),
        timeout_s=int(getattr(args, "timeout_s", 180) or 180),
        workers=int(getattr(args, "workers", 4) or 4),
        max_contexts=int(getattr(args, "max_contexts", 0) or 0),
        max_context_chars=int(getattr(args, "max_context_chars", 0) or 0),
        max_answer_chars=int(getattr(args, "max_answer_chars", 0) or 0),
    )
    eval_out = await _cmd_evaluate(eval_args)

    return {"collect": collect_out, "evaluate": eval_out, "out_dir": str(out_dir)}


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "collect":
        asyncio.run(_cmd_collect(args))
        return 0

    if args.command == "evaluate":
        asyncio.run(_cmd_evaluate(args))
        return 0

    if args.command == "run":
        asyncio.run(_cmd_run(args))
        return 0

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
