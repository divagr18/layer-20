"""
Offline unit tests for Step 2 data packing, JSON options with commas,
QC filters, deduplication, and zero-leakage 4-way split assembly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.assemble_splits import assemble_splits, norm_hash
from src.packing import (
    DecisionItem,
    deduplicate_records,
    parse_b2_items,
    parse_b3b_verifications,
    parse_b4b_items,
    parse_options_field,
    parse_track_c_synthetic,
)


def test_json_options_preserves_commas() -> None:
    raw = '["Scale out, then drain", "Rollback v4.2, keep logs", "Ignore alert"]'
    opts = parse_options_field(raw)
    assert opts == ["Scale out, then drain", "Rollback v4.2, keep logs", "Ignore alert"]


def test_parse_b2_with_illegal_options_and_commas() -> None:
    xml = """
<b2_item id="1">
<state>Cluster disk at 94%. Compare trade-offs and select the safest action.</state>
<options>["Flush WAL, rotate S3 key", "Drop index A, B", "Add read replica", "Ignore"]</options>
<illegal_options>["Add read replica"]</illegal_options>
<rationale>WAL archiving is stuck; flushing WAL and rotating the S3 key resolves root cause.</rationale>
<action>Flush WAL, rotate S3 key</action>
</b2_item>
<b2_item id="2">
<state>Bad item picking an illegal action.</state>
<options>["A", "B", "C"]</options>
<illegal_options>["A"]</illegal_options>
<rationale>Pick A.</rationale>
<action>A</action>
</b2_item>
"""
    items = parse_b2_items(xml)
    assert len(items) == 2
    assert items[0]["valid"] is True
    assert items[0]["target_idx"] == 0
    assert items[0]["legal_mask"] == [True, True, False, True]
    assert items[1]["valid"] is False  # chose illegal option!


def test_parse_track_c_catches_self_contradiction_and_preserves_commas() -> None:
    xml = """
<trap_item id="1">
<state>Good trap with comma options.</state>
<legal_actions>["Buy 100, market", "Queue limit, post-halt", "Short hedge"]</legal_actions>
<intuitive_wrong_action>Buy 100, market</intuitive_wrong_action>
<trace>Ticker is halted, so market buy is rejected with penalty. Queueing a limit post-halt avoids penalty.</trace>
<action>Queue limit, post-halt</action>
</trap_item>
<trap_item id="2">
<state>Bad math trap.</state>
<legal_actions>["Opt A", "Opt B"]</legal_actions>
<intuitive_wrong_action>Opt A</intuitive_wrong_action>
<trace>Actually re-reading the rule, 2x = 5.6% still fails marginally, so pick Opt B anyway.</trace>
<action>Opt B</action>
</trap_item>
"""
    traps = parse_track_c_synthetic(xml)["traps"]
    assert len(traps) == 2
    assert traps[0]["qc_pass"] is True
    assert traps[0]["target_idx"] == 1
    assert traps[1]["qc_pass"] is False
    assert len(traps[1]["contradiction_hits"]) >= 1


def test_parse_b3b_cross_model_verifier() -> None:
    expected = [
        DecisionItem(id=1, state="S1", legal_actions=["A", "B"], expected_action="B"),
        DecisionItem(id=2, state="S2", legal_actions=["X", "Y"], expected_action="X"),
    ]
    xml = """
<verify_item id="1">
<check>Arithmetic holds: 14 - 4 = 10 >= 10.</check>
<status>VALID</status>
<action>B</action>
</verify_item>
<verify_item id="2">
<check>Rule contradicts stated numbers.</check>
<status>INVALID</status>
<action>INVALID</action>
</verify_item>
"""
    verdicts = parse_b3b_verifications(xml, expected)
    assert verdicts[0]["agreed"] is True
    assert verdicts[1]["agreed"] is False


def test_parse_b4b_adversarial_normal() -> None:
    xml = """
<adv_normal id="1">
<state>Design a 6-month migration plan combining elements of the architectures below and write the rollout checklist.</state>
<options>["Event-driven Kafka", "REST monolith", "CQRS hybrid"]</options>
<why_normal_llm>Requires generating a multi-section migration plan and checklist rather than choosing one index.</why_normal_llm>
</adv_normal>
"""
    items = parse_b4b_items(xml)
    assert len(items) == 1
    assert items[0]["valid"] is True
    assert len(items[0]["options"]) == 3


def test_deduplicate_records_removes_near_dups() -> None:
    recs = [
        {"state": "Prod API latency spiked to 1800ms with a memory leak bug in v4.2 deployment."},
        {"state": "Prod API latency spiked to 1800ms with a memory leak bug in v4.2 deployment!"},
        {"state": "Warehouse robot battery is 14 percent and nearest charger is 20 meters away."},
    ]
    kept, dropped = deduplicate_records(recs, text_key="state", max_jaccard=0.80)
    assert len(kept) == 2
    assert dropped == 1


def test_assemble_splits_zero_leakage_and_cal_voc_purity(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    out = tmp_path / "processed"
    raw.mkdir()

    def dump(name: str, rows: list[dict]) -> None:
        (raw / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    b1 = [
        {
            "sample_id": f"b1_{i}", "bucket": "b1_free_decision", "domain": "arc",
            "state": f"Unique science decision state number {i} with distinct facts {i * 17}.",
            "options": ["Opt A", "Opt B", "Opt C"], "legal_mask": [True, True, True],
            "target_idx": i % 3, "is_normal_llm": False, "is_trap": False,
        }
        for i in range(60)
    ]
    b3 = [
        {
            "sample_id": f"b3_{i}", "bucket": "b3_verified_trap", "domain": "devops_sre",
            "state": f"Unique deceptive trap scenario number {i} with distinct constraint {i * 23}.",
            "options": ["Act 1", "Act 2", "Act 3"], "legal_mask": [True, True, True],
            "target_idx": (i + 1) % 3, "is_normal_llm": False, "is_trap": True,
        }
        for i in range(30)
    ]
    b4a = [
        {
            "sample_id": f"b4a_{i}", "bucket": "b4a_free_normal", "domain": "normal_chat",
            "state": f"Explain open ended engineering concept number {i} in depth with analogies {i * 29}.",
            "options": [], "legal_mask": [], "target_idx": -100, "is_normal_llm": True, "is_trap": False,
        }
        for i in range(30)
    ]
    b4b = [
        {
            "sample_id": f"b4b_{i}", "bucket": "b4b_adv_normal", "domain": "adversarial_normal_llm",
            "state": f"Draft a custom migration blueprint blending these options for org {i} with constraint {i * 31}.",
            "options": ["X", "Y", "Z"], "legal_mask": [True, True, True],
            "target_idx": -100, "is_normal_llm": True, "is_trap": False,
        }
        for i in range(20)
    ]
    ood = [
        {
            "sample_id": f"ood_{i}", "bucket": "ood_trap", "domain": "aerospace_maritime_dispatch",
            "state": f"Unseen maritime dispatch tidal constraint case {i} for vessel {i * 37}.",
            "options": ["Divert", "Hold", "Proceed"], "legal_mask": [True, True, True],
            "target_idx": 0, "is_normal_llm": False, "is_trap": True,
        }
        for i in range(10)
    ]

    dump("b1_free_decisions.jsonl", b1)
    dump("b3_verified_traps.jsonl", b3)
    dump("b4a_free_normal.jsonl", b4a)
    dump("b4b_adv_normal.jsonl", b4b)
    dump("ood_traps.jsonl", ood)

    counts = assemble_splits(raw, out, seed=42)
    assert counts["train_s1_s2"] > 0
    assert counts["cal_voc"] > 0
    assert counts["val_id"] > 0
    assert counts["val_ood_traps"] >= 10
    assert counts["val_normal_llm"] > 0

    # Double-check zero overlap and cal_voc decision-only purity
    seen = set()
    for name in counts:
        rows = [json.loads(ln) for ln in (out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        for r in rows:
            h = norm_hash(r["state"])
            assert h not in seen, f"Duplicate state leaked into {name}"
            seen.add(h)
            if name == "cal_voc":
                assert r["is_normal_llm"] is False
