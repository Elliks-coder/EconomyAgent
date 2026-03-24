# Agent Evaluation (RAGAS)

This folder contains evaluation datasets (questions) and generated reports.

## Quick Start

1. Ensure `backend/.env` is configured with `ALIYUN_API_KEY`.
2. Run:

```powershell
cd D:\EconomyAgent\EconomyAgent\backend
.\venv\Scripts\python.exe -m app.eval.cli run --dataset evals/datasets/demo_questions.jsonl --max-items 3
```

Outputs will be written to `backend/evals/reports/<timestamp>/`.

