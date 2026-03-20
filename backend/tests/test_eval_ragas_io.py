import json


def test_load_questions_jsonl_roundtrip(tmp_path):
    from app.eval.io import load_questions_jsonl

    p = tmp_path / "questions.jsonl"
    rows = [
        {"id": "q1", "question": "比亚迪在2026年的战略布局？"},
        {"id": "q2", "question": "宁德时代的竞争格局？", "metadata": {"tag": "demo"}},
    ]
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    out = load_questions_jsonl(p)
    assert [r["id"] for r in out] == ["q1", "q2"]
    assert out[0]["question"]
    assert out[1]["metadata"]["tag"] == "demo"


def test_samples_to_ragas_dataset_has_required_columns():
    from app.eval.ragas_runner import samples_to_ragas_dataset

    samples = [
        {
            "id": "q1",
            "question": "Q?",
            "answer": "A",
            "contexts": ["c1", "c2"],
        }
    ]
    ds = samples_to_ragas_dataset(samples)
    assert set(ds.column_names) >= {"user_input", "response", "retrieved_contexts"}
    row0 = ds[0]
    assert row0["user_input"] == "Q?"
    assert row0["response"] == "A"
    assert row0["retrieved_contexts"] == ["c1", "c2"]

