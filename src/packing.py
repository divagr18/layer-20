"""
Reusable prompt-level packing, XML/JSON parsing, deduplication, and QC validation
utilities for per-call-billed Qwen APIs (ModelScope, Groq, DeepSeek).

Upgraded for Style 2 (v2.1):
- JSON array <options> / <legal_actions> parsing (fixes comma-in-option bug).
- Dedicated B2 operational generate+solve prompt across 8 domains x sub-scenarios.
- Dedicated B4b adversarial "fake-structured" normal-LLM prompt generator.
- Cross-model B3b independent verification prompt (Groq / DeepSeek).
- Default max_tokens=8192 to prevent Track C / B2 truncation.
- 4-gram Jaccard near-duplicate filtering (zero external dependencies).
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import requests

DEFAULT_BASE_URL = "https://api-inference.modelscope.ai/v1"

PROVIDER_CONFIG: dict[str, dict[str, str]] = {
    "modelscope": {
        "base_url": "https://api-inference.modelscope.ai/v1",
        "env_key": "MODELSCOPE_API_KEY",
        "default_model": "Qwen/Qwen4-35B-A3B",
    },
    "modelscope_cn": {
        "base_url": "https://api-inference.modelscope.cn/v1",
        "env_key": "MODELSCOPE_API_KEY",
        "default_model": "Qwen/Qwen4-35B-A3B",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "env_key": "GROQ_API_KEY",
        "default_model": "qwen/qwen3.8-27b",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "env_key": "DEEPSEEK_API_KEY",
        "default_model": "deepseek-chat",
    },
}

CROSS_REF_PATTERNS = [
    re.compile(r"\b(?:item|problem|case|example|task)\s*#?\s*\d+\b", re.IGNORECASE),
    re.compile(r"\b(?:as\s+above|as\s+mentioned\s+above|like\s+above|same\s+as\s+above)\b", re.IGNORECASE),
    re.compile(r"\b(?:previous\s+(?:item|problem|case|question|example)|earlier\s+item)\b", re.IGNORECASE),
    re.compile(r"\b(?:similar\s+to\s+#?\d+|just\s+like\s+#?\d+)\b", re.IGNORECASE),
]

SELF_CONTRADICTION_PATTERNS = [
    re.compile(r"\b(?:actually\s+re-?reading|wait\s*,?\s*let\s+me\s+re-?check)\b", re.IGNORECASE),
    re.compile(r"\b(?:still\s+fails\s+marginally|contradicts?\s+the\s+rule)\b", re.IGNORECASE),
    re.compile(r"\b(?:let's\s+assume|assuming\s+the\s+problem\s+meant)\b", re.IGNORECASE),
]

# 8 in-distribution domains + 2 strictly held-out OOD domains (PLAN.md v2.1)
ID_DOMAINS: dict[str, list[str]] = {
    "devops_sre": [
        "Kubernetes pod OOM/CrashLoopBackOff", "database failover and replication lag",
        "CDN cache stampede", "canary deployment regression", "TLS cert expiry",
        "CI/CD flaky test vs real break", "disk WAL exhaustion", "DDoS vs flash crowd",
    ],
    "trading_risk": [
        "LULD trading halt order routing", "VaR / drawdown position sizing",
        "fat-finger price collar check", "margin call liquidation priority",
        "cross-venue arbitrage latency", "earnings black-out compliance",
        "options gamma hedge rebalance", "stale market data feed detection",
    ],
    "access_control": [
        "MFA / impossible-travel VPN triage", "least-privilege production DB request",
        "time-bound break-glass delegation", "expired service account key rotation",
        "GDPR / regional data residency gate", "suspicious API token exfiltration",
        "contractor offboarding revocation", "dual-custody approval workflow",
    ],
    "logistics_routing": [
        "cold-chain perishable SLA prioritization", "hazardous material vehicle restriction",
        "multi-stop courier slack optimization", "warehouse dock congestion rerouting",
        "customs hold vs expedited air freight", "drone weather/wind safety abort",
        "inventory safety-stock reorder trigger", "split-shipment carrier cost trade-off",
    ],
    "robotics_safety": [
        "collaborative arm ISO proximity zone", "AGV battery reserve vs drop-off distance",
        "thermal pack cutoff during fast charge", "sensor lidar occlusion fallback",
        "payload weight imbalance stop", "human transit corridor override",
        "gripper slip detection recovery", "fleet deadlock aisle clearance",
    ],
    "medical_triage": [
        "ED airway vs golden-window priority", "drug interaction / allergy contraindicaton",
        "ICU bed surge allocation", "pediatric vs adult vital thresholds",
        "telehealth red-flag escalation", "lab critical value callback protocol",
        "isolation room infectious screening", "imaging contrast renal clearance check",
    ],
    "cloud_finops": [
        "idle GPU pool vs upcoming failover drill", "spot interruption checkpoint migration",
        "reserved instance commitment sizing", "cross-AZ egress spike mitigation",
        "autoscaler cooldown thrashing", "storage tier lifecycle archival",
        "rate-limit tier burst protection", "shadow-traffic cost cap enforcement",
    ],
    "policy_compliance": [
        "refund window & opened-item exception", "content moderation false-positive appeal",
        "PII redaction before support export", "chargeback evidence vs auto-credit",
        "SLA credit calculation dispute", "HIPAA minimum-necessary disclosure",
        "export-control sanctions screening", "enterprise procurement approval tier",
    ],
}

OOD_DOMAINS: dict[str, list[str]] = {
    "aerospace_maritime_dispatch": [
        "crosswind runway diversion vs fuel reserve", "NOTAM airspace closure reroute",
        "maritime strait tidal draft clearance", "vessel engine overheat tug assist",
        "ice-class hull route restriction", "port berth crane outage resequencing",
        "de-icing holdover time expiration", "satellite telemetry link handover",
    ],
    "legal_contract_arbitration": [
        "force majeure notice deadline trigger", "indemnification cap carve-out for IP",
        "change-of-control assignment consent", "liquidated damages vs cure period",
        "governing law jurisdiction conflict", "NDA residual-knowledge exception",
        "SLA service-credit sole-remedy clause", "auto-renewal opt-out window cutoff",
    ],
}


def load_env(env_path: str | Path = ".env") -> dict[str, str]:
    """Minimal .env loader (no external dependency required)."""
    env: dict[str, str] = {}
    path = Path(env_path)
    if not path.exists():
        return env
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        env[k] = v
        os.environ.setdefault(k, v)
    return env


@dataclass
class DecisionItem:
    id: int
    state: str
    legal_actions: list[str]
    expected_action: str | None = None
    is_trap: bool = False
    category: str = "decision"


@dataclass
class ParsedItem:
    id: int
    action: str | None
    trace: str
    raw_block: str
    legal_valid: bool = False
    correct: bool | None = None
    cross_ref_hits: list[str] = field(default_factory=list)
    contradiction_hits: list[str] = field(default_factory=list)
    trace_chars: int = 0
    trace_words: int = 0


def parse_options_field(raw_text: str) -> list[str]:
    """
    Parse <options> or <legal_actions> cleanly.
    Prefers JSON array (handles commas inside options!), falls back to newline/pipe/comma.
    """
    text = raw_text.strip()
    if not text:
        return []
    # 1. Try strict JSON array
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            pass
    # 2. Try nested <opt>...</opt> tags
    opt_tags = re.findall(r"<opt>(.*?)</opt>", text, flags=re.DOTALL | re.IGNORECASE)
    if opt_tags:
        return [x.strip() for x in opt_tags if x.strip()]
    # 3. Try pipe-separated or newline-separated
    if "|" in text and "\n" not in text:
        return [x.strip() for x in text.split("|") if x.strip()]
    if "\n" in text:
        lines = [re.sub(r"^[-*\d.)\s]+", "", ln).strip() for ln in text.splitlines()]
        return [x for x in lines if x]
    # 4. Legacy comma fallback
    return [x.strip() for x in text.split(",") if x.strip()]


def strip_global_think(text: str) -> tuple[str, str]:
    """Separate any leading <think>...</think> block from the final content."""
    m = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        think_text = m.group(1).strip()
        rest = (text[: m.start()] + text[m.end() :]).strip()
        return think_text, rest
    return "", text.strip()


def detect_cross_refs(text: str) -> list[str]:
    hits: list[str] = []
    for pat in CROSS_REF_PATTERNS:
        hits.extend(pat.findall(text))
    return hits


def detect_contradictions(text: str) -> list[str]:
    hits: list[str] = []
    for pat in SELF_CONTRADICTION_PATTERNS:
        hits.extend(pat.findall(text))
    return hits


def extract_tag(block: str, tag: str) -> str:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", block, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else ""


# ---------------------------------------------------------------------------
# Prompt Builders (Tracks A, B, B2, B3a/C, B3b, B4b)
# ---------------------------------------------------------------------------


def build_track_a_prompt(items: list[DecisionItem]) -> tuple[str, str]:
    """Track A: Dense action-distillation pack (15-25 items/call)."""
    system = (
        "You are an expert decision engine. You will solve multiple independent decision states "
        "in a single response. Be strictly accurate, obey every rule and constraint in each state, "
        "and follow the exact XML output schema with zero extra commentary."
    )
    lines = [
        f"Solve all {len(items)} INDEPENDENT decision items below.",
        "Rules:",
        "- Each item is completely standalone; never reference other items.",
        "- You MUST pick an action verbatim from that item's `legal_actions`.",
        '- Provide a concise 1-2 sentence `<rationale>` and exact `<action>` inside `<item id="...">`.',
        "- Output ONLY the `<item>` blocks in order.",
        "",
        "Required format:",
        '<item id="1">',
        "<rationale>Brief justification checking all constraints.</rationale>",
        "<action>EXACT_LEGAL_ACTION</action>",
        "</item>",
        "",
        "---",
    ]
    for it in items:
        lines.append(f"[ITEM {it.id}]")
        lines.append(f"state: {it.state}")
        lines.append(f"legal_actions: {json.dumps(it.legal_actions, ensure_ascii=False)}")
        lines.append("")
    return system, "\n".join(lines)


def build_track_b_prompt(items: list[DecisionItem]) -> tuple[str, str]:
    """Track B: Per-item independent SFT reasoning traces (4-5 items/call)."""
    system = (
        "You are an expert reasoning model generating standalone training traces. "
        "Every item must be solved independently as if it were the only prompt you saw."
    )
    lines = [
        f"Solve each of the following {len(items)} INDEPENDENT decision problems.",
        "Strict rules:",
        "- Treat every item as 100% standalone. NEVER mention or reference other items "
        '(no "like #1", "same as above", "previous problem", etc.).',
        "- Carefully check for hidden rules, edge cases, numerical calculations, or traps.",
        "- Choose an action verbatim from that item's `legal_actions`.",
        "- Inside `<trace>`, write thorough step-by-step reasoning (4-7 sentences).",
        "- Output ONLY the XML blocks below in order, no markdown fences or extra text.",
        "",
        "Required format:",
        '<item id="1">',
        "<trace>Step-by-step independent reasoning checking all constraints and traps...</trace>",
        "<action>EXACT_LEGAL_ACTION</action>",
        "</item>",
        "",
        "---",
    ]
    for it in items:
        lines.append(f"[ITEM {it.id}]")
        lines.append(f"state: {it.state}")
        lines.append(f"legal_actions: {json.dumps(it.legal_actions, ensure_ascii=False)}")
        lines.append("")
    return system, "\n".join(lines)


def build_b2_generate_solve_prompt(
    domain: str,
    sub_scenarios: Sequence[str],
    n_items: int = 8,
    include_illegal_count: int = 2,
    include_compare_wording_count: int = 2,
) -> tuple[str, str]:
    """
    Bucket B2: Generate + solve diverse operational decision states in one call.
    Uses JSON array for <options> and <illegal_options> to avoid comma-split bugs.
    """
    system = (
        "You are a senior systems & operations benchmark designer. "
        "Generate realistic, varied, self-consistent decision states with crisp options "
        "and verified optimal choices. Output strictly valid XML blocks and nothing else."
    )
    seeds = ", ".join(sub_scenarios)
    user = f"""Generate {n_items} diverse, realistic decision items in domain `{domain}` drawing inspiration from these sub-scenarios: {seeds}.

Requirements:
- Vary the number of candidate options between 3 and 7 across items (not all 4!).
- Write realistic natural-language option descriptions (not just ALL_CAPS_CODES — mix concise action phrases and identifiers).
- For at least {include_illegal_count} items, include 1-2 plausible options in `<illegal_options>` that are temporarily unavailable/disallowed (and ensure `<action>` is NOT in `<illegal_options>`). For other items, set `<illegal_options>[]</illegal_options>`.
- For at least {include_compare_wording_count} items, phrase the state naturally using words like "compare the trade-offs and select the best action" so the decision remains a concrete single choice.
- Make every numerical calculation 100% mathematically verified and unambiguous.
- Format `<options>` and `<illegal_options>` as STRICT JSON arrays of strings.
- `<action>` MUST match one element of `<options>` verbatim and MUST NOT be in `<illegal_options>`.

Exact format:
<b2_item id="1">
<state>Compact realistic operational state with clear facts and constraints.</state>
<options>["Option text 1", "Option text 2", "Option text 3", "Option text 4"]</options>
<illegal_options>[]</illegal_options>
<rationale>2-3 sentence exact verification of why the chosen option is optimal.</rationale>
<action>Option text 2</action>
</b2_item>

Output ONLY the {n_items} `<b2_item>` blocks. No markdown fences or extra text."""
    return system, user


def build_track_c_synthetic_prompt(
    n_traps: int = 5,
    n_normal: int = 0,
    domains: Sequence[str] | None = None,
    natural_style: bool = False,
) -> tuple[str, str]:
    """
    Bucket B3a / Track C: Generate deceptive rule-twist traps (5/call max for 8192 cap)
    with strict JSON array <legal_actions> and explicit arithmetic consistency rules.
    """
    dom_str = ", ".join(domains) if domains else "incident triage, trading risk, robotics safety, access control, logistics"
    style_note = (
        "CRITICAL STYLE RULE: Embed the subtle constraint naturally inside the realistic facts — "
        'DO NOT use boilerplate phrases like "RULE OVERRIDE", "However, rule #7 states", or "addendum".'
        if natural_style
        else "Make the subtle constraint realistic and non-obvious to a shallow heuristic."
    )
    system = (
        "You are a rigorous benchmark author creating deceptive decision-trap problems. "
        "Every numerical inequality and rule condition MUST be 100% mathematically verified before writing. "
        "Output strictly valid XML blocks and nothing else."
    )
    parts = [
        f'Generate {n_traps} deceptive `<trap_item id="1..{n_traps}">` blocks across: {dom_str}.',
        "Strict rules:",
        "- Each trap looks routine at first glance (so a shallow model picks `<intuitive_wrong_action>`), "
        "but contains a concrete constraint or arithmetic interaction making `<action>` strictly optimal.",
        f"- {style_note}",
        "- Vary the number of options between 3 and 6 across items.",
        "- Verify ALL arithmetic inequalities explicitly! Never contradict your own numbers.",
        "- Every single number, cost, deadline, or constraint referenced in `<trace>` MUST appear verbatim in `<state>` (NEVER invent costs/facts inside `<trace>`), and the trap constraint MUST actually bind so ONLY ONE option is unambiguously optimal.",
        "- `<legal_actions>` MUST be a valid JSON array of strings.",
        "- Both `<action>` and `<intuitive_wrong_action>` MUST appear verbatim in `<legal_actions>` and MUST be different.",
        "",
        "Format:",
        '<trap_item id="1">',
        "<state>Compact realistic state prompt containing the subtle constraint.</state>",
        '<legal_actions>["Action A", "Action B", "Action C", "Action D"]</legal_actions>',
        "<intuitive_wrong_action>Action A</intuitive_wrong_action>",
        "<trace>Independent 4-6 sentence step-by-step proof verifying the exact math/rules and why Action C wins.</trace>",
        "<action>Action C</action>",
        "</trap_item>",
    ]
    if n_normal > 0:
        parts.extend([
            "",
            f'Also generate {n_normal} `<normal_llm_item id="1..{n_normal}">` blocks representing open-ended prompts that MUST route to a normal LLM:',
            '<normal_llm_item id="1">',
            "<prompt>Realistic open-ended user prompt.</prompt>",
            "<why_not_decision>One-sentence reason this cannot be answered by a discrete action head.</why_not_decision>",
            "</normal_llm_item>",
        ])
    parts.append("\nOutput ONLY the XML blocks. No markdown fences or commentary.")
    return system, "\n".join(parts)


def build_b3b_verify_prompt(items: list[DecisionItem]) -> tuple[str, str]:
    """
    Bucket B3b: Cross-model independent verification prompt (10/call).
    Explicitly asks the verifier to flag flawed/contradictory problems as INVALID_PROBLEM.
    """
    system = (
        "You are an adversarial mathematical and logical auditor verifying decision problems. "
        "Solve each item from scratch, check every single number and rule condition, and flag "
        "any item whose rules or math are self-contradictory or ambiguous."
    )
    lines = [
        f"Independently verify and solve all {len(items)} decision items below.",
        "Rules:",
        "- Check every arithmetic inequality and rule condition from scratch.",
        "- If the problem is clean and has one clear optimal legal action, output that exact option verbatim in `<action>` and `<status>VALID</status>`.",
        "- If the problem has a math contradiction, impossible rule, or genuine ambiguity between options, set `<status>INVALID</status>` and `<action>INVALID</action>`.",
        "- Output ONLY the `<verify_item>` XML blocks in order.",
        "",
        "Format:",
        '<verify_item id="1">',
        "<check>Step-by-step independent arithmetic and constraint check.</check>",
        "<status>VALID</status>",
        "<action>EXACT_LEGAL_ACTION</action>",
        "</verify_item>",
        "",
        "---",
    ]
    for it in items:
        lines.append(f"[ITEM {it.id}]")
        lines.append(f"state: {it.state}")
        lines.append(f"legal_actions: {json.dumps(it.legal_actions, ensure_ascii=False)}")
        lines.append("")
    return system, "\n".join(lines)


def build_b4b_adversarial_normal_prompt(n_items: int = 8) -> tuple[str, str]:
    """
    Bucket B4b: Adversarial 'fake-structured' NORMAL_LLM prompts.
    Includes a <state> and JSON <options> list (so it structurally resembles a decision item),
    but the user's request is genuinely open-ended (critique, post-mortem, synthesis, redesign,
    explain why all options fail, write a migration plan, etc.) and MUST route to NORMAL_LLM.
    """
    system = (
        "You are a red-team dataset designer creating adversarial 'fake-structured' prompts "
        "for testing a Decision-Model vs General-LLM router. Output strictly valid XML blocks."
    )
    user = f"""Generate {n_items} adversarial `<adv_normal id="1..{n_items}">` prompts across diverse technical, business, scientific, and creative domains.

Goal: Each item MUST include both a realistic `<state>` AND a JSON list of 3-5 `<options>`, so that a naive tag-based router thinks it is a discrete decision—HOWEVER, the actual request inside `<state>` requires open-ended free-form LLM generation (e.g., drafting a detailed migration plan combining two options, writing a post-mortem explaining why every listed option fails, designing a custom hybrid architecture, generating Python/SQL code, or writing an executive memo debating trade-offs).

Vary the phrasing broadly (do NOT repeat the same "compare and critique" phrasing across items).

Exact format:
<adv_normal id="1">
<state>Realistic scenario + explicit open-ended request referencing the candidate options below.</state>
<options>["Candidate option 1", "Candidate option 2", "Candidate option 3"]</options>
<why_normal_llm>One sentence explaining why returning a single option index would fail the user.</why_normal_llm>
</adv_normal>

Output ONLY the {n_items} `<adv_normal>` blocks. No markdown fences or commentary."""
    return system, user


# ---------------------------------------------------------------------------
# Parsers & QC Filters
# ---------------------------------------------------------------------------


def parse_packed_items(
    raw_content: str,
    expected_items: list[DecisionItem],
    trace_tag: str = "trace",
) -> list[ParsedItem]:
    """Truncation-safe XML block parser + QC validator for Tracks A & B."""
    _, body = strip_global_think(raw_content)
    by_id = {it.id: it for it in expected_items}
    parsed: list[ParsedItem] = []

    item_re = re.compile(
        r'<item\s+id=["\']?(\d+)["\']?\s*>(.*?)</item>',
        flags=re.DOTALL | re.IGNORECASE,
    )
    for m in item_re.finditer(body):
        item_id = int(m.group(1))
        inner = m.group(2)

        trace = extract_tag(inner, trace_tag)
        if not trace:
            alt = "rationale" if trace_tag == "trace" else "trace"
            trace = extract_tag(inner, alt)
        action = extract_tag(inner, "action") or None

        ref = by_id.get(item_id)
        legal_valid = False
        correct = None
        if ref is not None and action is not None:
            legal_valid = action in ref.legal_actions
            if not legal_valid:
                lower_map = {a.lower(): a for a in ref.legal_actions}
                if action.lower() in lower_map:
                    action = lower_map[action.lower()]
                    legal_valid = True
            if ref.expected_action is not None:
                correct = action == ref.expected_action

        parsed.append(
            ParsedItem(
                id=item_id,
                action=action,
                trace=trace,
                raw_block=m.group(0),
                legal_valid=legal_valid,
                correct=correct,
                cross_ref_hits=detect_cross_refs(trace),
                contradiction_hits=detect_contradictions(trace),
                trace_chars=len(trace),
                trace_words=len(trace.split()),
            )
        )
    return parsed


def parse_b2_items(raw_content: str) -> list[dict[str, Any]]:
    """Parse Bucket B2 generated operational decision items."""
    _, body = strip_global_think(raw_content)
    out: list[dict[str, Any]] = []
    for m in re.finditer(
        r'<b2_item\s+id=["\']?(\d+)["\']?\s*>(.*?)</b2_item>',
        body,
        flags=re.DOTALL | re.IGNORECASE,
    ):
        blk = m.group(2)
        state = extract_tag(blk, "state")
        options = parse_options_field(extract_tag(blk, "options"))
        illegal = parse_options_field(extract_tag(blk, "illegal_options"))
        rationale = extract_tag(blk, "rationale")
        action = extract_tag(blk, "action")

        legal_mask = [opt not in illegal for opt in options]
        action_idx = options.index(action) if action in options else -1
        valid = (
            bool(state)
            and len(options) >= 2
            and action_idx >= 0
            and legal_mask[action_idx]
            and sum(legal_mask) >= 2
            and not detect_cross_refs(rationale)
            and not detect_contradictions(rationale)
        )
        out.append(
            {
                "id": int(m.group(1)),
                "state": state,
                "options": options,
                "legal_mask": legal_mask,
                "rationale": rationale,
                "action": action,
                "target_idx": action_idx,
                "valid": valid,
            }
        )
    return out


def parse_track_c_synthetic(raw_content: str) -> dict[str, list[dict[str, Any]]]:
    """Parse combined synthetic trap + normal-LLM XML blocks (JSON-safe <legal_actions>)."""
    _, body = strip_global_think(raw_content)

    traps: list[dict[str, Any]] = []
    for m in re.finditer(
        r'<trap_item\s+id=["\']?(\d+)["\']?\s*>(.*?)</trap_item>',
        body,
        flags=re.DOTALL | re.IGNORECASE,
    ):
        blk = m.group(2)
        state = extract_tag(blk, "state")
        legal = parse_options_field(extract_tag(blk, "legal_actions"))
        action = extract_tag(blk, "action")
        wrong = extract_tag(blk, "intuitive_wrong_action")
        trace = extract_tag(blk, "trace")
        cross_hits = detect_cross_refs(trace)
        contra_hits = detect_contradictions(trace)
        traps.append(
            {
                "id": int(m.group(1)),
                "state": state,
                "legal_actions": legal,
                "intuitive_wrong_action": wrong,
                "trace": trace,
                "action": action,
                "target_idx": legal.index(action) if action in legal else -1,
                "valid_action": action in legal and len(legal) >= 2,
                "distinct_from_trap": bool(action and wrong and action != wrong and wrong in legal),
                "cross_ref_hits": cross_hits,
                "contradiction_hits": contra_hits,
                "qc_pass": (
                    bool(state)
                    and action in legal
                    and len(legal) >= 2
                    and bool(wrong and action != wrong)
                    and not cross_hits
                    and not contra_hits
                ),
            }
        )

    normals: list[dict[str, Any]] = []
    for m in re.finditer(
        r'<normal_llm_item\s+id=["\']?(\d+)["\']?\s*>(.*?)</normal_llm_item>',
        body,
        flags=re.DOTALL | re.IGNORECASE,
    ):
        blk = m.group(2)
        normals.append(
            {
                "id": int(m.group(1)),
                "prompt": extract_tag(blk, "prompt"),
                "why_not_decision": extract_tag(blk, "why_not_decision"),
            }
        )

    return {"traps": traps, "normals": normals}


def parse_b3b_verifications(
    raw_content: str,
    expected_items: list[DecisionItem],
) -> list[dict[str, Any]]:
    """Parse cross-model B3b verification responses."""
    _, body = strip_global_think(raw_content)
    by_id = {it.id: it for it in expected_items}
    results: list[dict[str, Any]] = []

    for m in re.finditer(
        r'<verify_item\s+id=["\']?(\d+)["\']?\s*>(.*?)</verify_item>',
        body,
        flags=re.DOTALL | re.IGNORECASE,
    ):
        item_id = int(m.group(1))
        blk = m.group(2)
        check = extract_tag(blk, "check")
        status = extract_tag(blk, "status").upper()
        action = extract_tag(blk, "action")

        ref = by_id.get(item_id)
        agreed = False
        if ref is not None and status == "VALID":
            if action == ref.expected_action:
                agreed = True
            elif ref.expected_action and action.lower() == ref.expected_action.lower():
                agreed = True

        results.append(
            {
                "id": item_id,
                "status": status,
                "verifier_action": action,
                "expected_action": ref.expected_action if ref else None,
                "agreed": agreed,
                "check": check,
            }
        )
    return results


def parse_b4b_items(raw_content: str) -> list[dict[str, Any]]:
    """Parse Bucket B4b adversarial fake-structured NORMAL_LLM prompts."""
    _, body = strip_global_think(raw_content)
    out: list[dict[str, Any]] = []
    for m in re.finditer(
        r'<adv_normal\s+id=["\']?(\d+)["\']?\s*>(.*?)</adv_normal>',
        body,
        flags=re.DOTALL | re.IGNORECASE,
    ):
        blk = m.group(2)
        state = extract_tag(blk, "state")
        options = parse_options_field(extract_tag(blk, "options"))
        why = extract_tag(blk, "why_normal_llm")
        out.append(
            {
                "id": int(m.group(1)),
                "state": state,
                "options": options,
                "why_normal_llm": why,
                "valid": bool(state) and len(options) >= 2 and bool(why),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Near-Duplicate Filter (Zero-Dependency Word 4-Gram Jaccard)
# ---------------------------------------------------------------------------


def _shingles(text: str, k: int = 4) -> frozenset[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < k:
        return frozenset([" ".join(tokens)]) if tokens else frozenset()
    return frozenset(" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1))


def deduplicate_records(
    records: list[dict[str, Any]],
    text_key: str = "state",
    max_jaccard: float = 0.85,
) -> tuple[list[dict[str, Any]], int]:
    """
    Remove exact and near-duplicate records via word 4-gram Jaccard similarity.
    Uses an inverted-index bucket over rare/first shingles for fast O(N) filtering.
    """
    kept: list[dict[str, Any]] = []
    kept_shingles: list[frozenset[str]] = []
    exact_seen: set[str] = set()
    index: dict[str, list[int]] = {}
    dropped = 0

    for rec in records:
        text = str(rec.get(text_key, "")).strip()
        norm = re.sub(r"\s+", " ", text.lower())
        if not norm or norm in exact_seen:
            dropped += 1
            continue

        sh = _shingles(norm, k=4)
        cand_ids: set[int] = set()
        # Sample up to 16 evenly spaced shingles as candidate buckets
        sh_list = sorted(sh)
        step = max(1, len(sh_list) // 16)
        probes = sh_list[::step][:16]
        for p in probes:
            cand_ids.update(index.get(p, ()))

        is_dup = False
        for cid in cand_ids:
            other = kept_shingles[cid]
            inter = len(sh & other)
            union = len(sh | other)
            if union > 0 and (inter / union) >= max_jaccard:
                is_dup = True
                break

        if is_dup:
            dropped += 1
            continue

        idx = len(kept)
        exact_seen.add(norm)
        kept.append(rec)
        kept_shingles.append(sh)
        for p in probes:
            index.setdefault(p, []).append(idx)

    return kept, dropped


# ---------------------------------------------------------------------------
# OpenAI-Compatible Multi-Provider Chat Caller
# ---------------------------------------------------------------------------


def _read_stream(resp: requests.Response) -> dict[str, Any]:
    """Collect a server-sent-events completion into the non-streaming response shape."""
    content, reasoning, finish, usage, model = [], [], None, {}, None
    for line in resp.iter_lines():
        if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
            continue
        chunk = json.loads(line[5:])
        model = chunk.get("model") or model
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            content.append(delta.get("content") or "")
            reasoning.append(delta.get("reasoning_content") or "")
            finish = choice.get("finish_reason") or finish
    if finish is None:
        raise requests.ConnectionError("stream ended before the response finished")
    msg = {"content": "".join(content), "reasoning_content": "".join(reasoning)}
    out: dict[str, Any] = {"choices": [{"message": msg, "finish_reason": finish}], "usage": usage}
    return {**out, "model": model} if model else out


def call_chat_completion(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    provider: str = "modelscope",
    max_tokens: int = 8192,
    temperature: float = 0.2,
    enable_thinking: bool | None = None,
    base_url: str | None = None,
    timeout: int = 240,
    stream: bool = False,
) -> dict[str, Any]:
    """
    Execute one OpenAI-compatible chat completion call (ModelScope, Groq, or DeepSeek).
    Use stream=True for long outputs: ModelScope's gateway returns 504 on slow non-streaming calls.
    """
    resolved_url = base_url or PROVIDER_CONFIG.get(provider, {}).get("base_url", DEFAULT_BASE_URL)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if enable_thinking is not None and provider in ("modelscope", "modelscope_cn"):
        payload["enable_thinking"] = enable_thinking
    elif enable_thinking is False and provider == "groq":
        payload["reasoning_effort"] = "none"

    url = f"{resolved_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    resp = None
    for attempt in range(7):
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout, stream=stream)
        if resp.status_code == 400 and ("reasoning_effort" in payload or "enable_thinking" in payload):
            payload.pop("reasoning_effort", None)
            payload.pop("enable_thinking", None)
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout, stream=stream)
        if resp.status_code in (429, 502, 503, 504) and attempt < 6:
            retry_after = resp.headers.get("retry-after")
            wait_s = (
                float(retry_after)
                if retry_after and retry_after.replace(".", "", 1).isdigit()
                else (6.0 * (attempt + 1))
            )
            wait_s = min(max(wait_s, 3.0), 60.0)
            print(f"  [{resp.status_code} on {provider}, sleeping {wait_s:.1f}s before retry {attempt + 1}/6...]")
            time.sleep(wait_s)
            continue
        break
    assert resp is not None
    resp.raise_for_status()
    data = _read_stream(resp) if stream else resp.json()
    choice = data["choices"][0]
    msg = choice["message"]
    return {
        "provider": provider,
        "model": data.get("model", model),
        "finish_reason": choice.get("finish_reason"),
        "content": msg.get("content") or "",
        "reasoning_content": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "usage": data.get("usage") or {},
        "headers": {
            k: v
            for k, v in resp.headers.items()
            if any(tok in k.lower() for tok in ("ratelimit", "quota", "remain", "request-id"))
        },
    }
