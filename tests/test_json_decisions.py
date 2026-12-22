"""End-to-end check of the B5 generator against a fake API (no network)."""

from __future__ import annotations

import json
import re

from scripts.generate_json_decisions import finalize, plan_batch, read_jsonl, step_generate, step_solve


def _fake_call(role: str, system: str, user: str) -> tuple[str, str]:
    if role == "author":
        tag = str(abs(hash(user)) % 10**9)
        filler = " ".join(f"w{tag}x{i}" for i in range(60))
        cases = "".join(
            f'<case id="{i}"><record>{{"note": "{filler}", "amount": {i}}}</record>'
            f"<reasoning>Amount is {i}.</reasoning><answer>{'approve' if i % 2 else 'deny'}</answer></case>"
            for i in range(1, 4)
        )
        bad = '<case id="4"><record>{not json}</record><reasoning>x</reasoning><answer>approve</answer></case>'
        return f'<instructions>Choose.</instructions><policy>Odd amounts pass {filler}.</policy><options>{{"approve": "Yes.", "deny": "No."}}</options>{cases}{bad}', "fake"
    assert "Amount is" not in user, "solver must not see the author's reasoning"
    out = ""
    for i, block in enumerate(user.split("[CASE ")[1:], 1):
        amount = int(re.search(r'amount"?: ?(\d+)', block).group(1))
        ans = "approve" if amount % 2 else "deny"
        if role == "solver2" and amount == 3:
            ans = "deny"
        out += f'<solve id="{i}"><check>c</check><answer>{ans}</answer></solve>'
    return out, "fake"


def test_pipeline_keeps_only_agreed_cases_and_resumes(tmp_path) -> None:
    assert step_generate(tmp_path, _fake_call, 16, 4, 2, 7) == 0
    assert len(read_jsonl(tmp_path / "b5_raw.jsonl")) == 48  # the malformed case is dropped
    for solver in (1, 2):
        assert step_solve(tmp_path, _fake_call, solver, 3, 2, 7) == 0
    report = finalize(tmp_path, 7, set())
    assert report["outcome"] == {"kept": 32, "disagree": 16}

    train, dev, ood = (read_jsonl(tmp_path / f"b5_{s}.jsonl") for s in ("train", "dev", "dev_ood"))
    groups = [{r["group"] for r in rows} for rows in (train, dev, ood)]
    assert not (groups[0] & groups[1]) and not (groups[0] & groups[2]) and ood and dev
    for r in train + dev + ood:
        amount = int(re.search(r'amount"?: ?(\d+)', r["state"]).group(1))
        assert r["options"][r["target_idx"]].startswith("approve" if amount % 2 else "deny")

    def boom(*_):
        raise AssertionError("resume must not call the API again")

    assert step_generate(tmp_path, boom, 16, 4, 2, 7) == 0
    assert step_solve(tmp_path, boom, 1, 3, 2, 7) == 0


def test_rows_overlapping_eval_data_are_rejected(tmp_path) -> None:
    from src.packing import _shingles

    step_generate(tmp_path, _fake_call, 1, 4, 1, 7)
    step_solve(tmp_path, _fake_call, 1, 3, 1, 7)
    step_solve(tmp_path, _fake_call, 2, 3, 1, 7)
    banned = _shingles(json.dumps(read_jsonl(tmp_path / "b5_raw.jsonl")[0]["record"]), k=8)
    assert finalize(tmp_path, 7, banned)["final"] == 0


def test_plan_is_deterministic_and_varied() -> None:
    plans = [plan_batch(i, 42) for i in range(160)]
    assert plans == [plan_batch(i, 42) for i in range(160)]
    assert {p["n_options"] for p in plans} == set(range(2, 10))
    assert len({p["domain"] for p in plans if not p["held_out"]}) == 10
    assert len({p["domain"] for p in plans if p["held_out"]}) == 2


def test_rewritten_pack_uses_only_the_final_version() -> None:
    from scripts.generate_json_decisions import parse_generated

    def pack(policy: str, answer: str) -> str:
        return (f'<instructions>Choose.</instructions><policy>{policy}</policy><options>{{"a": "A.", "b": "B."}}</options>'
                f'<case id="1"><record>{{"x": 1}}</record><reasoning>Because.</reasoning><answer>{answer}</answer></case>')

    rows, _ = parse_generated(pack("draft", "a") + "Let me fix that." + pack("final", "b"), plan_batch(0, 1), "t")
    assert [(r["policy"], r["answer"]) for r in rows] == [("final", "b")]
    once = pack("only", "a")
    rows, _ = parse_generated(once + once[once.index("<case"):].replace(">a<", ">b<"), plan_batch(0, 1), "t")
    assert [r["answer"] for r in rows] == ["b"]


def test_second_solver_only_sees_cases_the_first_agreed_with(tmp_path) -> None:
    def call(role, system, user):
        content, src = _fake_call(role, system, user)
        if role == "solver1":
            content = content.replace("<answer>deny</answer>", "<answer>approve</answer>")
        return content, src

    step_generate(tmp_path, call, 4, 4, 2, 7)
    step_solve(tmp_path, call, 1, 3, 2, 7)
    step_solve(tmp_path, call, 2, 3, 2, 7, agreed_only=True)
    assert len(read_jsonl(tmp_path / "b5_solver2.jsonl")) == 8  # case 2 of each pack was already rejected
    out = finalize(tmp_path, 7, set())["outcome"]
    assert "not_solved_yet" not in out and out["kept"] == 4


def test_large_run_plans_are_varied() -> None:
    plans = [plan_batch(i, 42) for i in range(192, 3400)]
    combos = {(p["topic"], p["setting"], p["length"], p["n_options"]) for p in plans}
    assert len(combos) > 0.97 * len(plans)
    assert 0.02 < sum(p["held_out"] for p in plans) / len(plans) < 0.03
