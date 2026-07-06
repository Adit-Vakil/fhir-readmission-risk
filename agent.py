"""Stage 4 — agentic clinical-summary layer (LangGraph + Claude).

Input : a patient's index-encounter FHIR resources.
Output: a structured risk abstract — key risk factors, contradictory signals,
        suggested follow-up.

Grounding contract (this is what makes faithfulness programmatically testable):
  * Retrieval is RAG over the PATIENT'S OWN FHIR fields only — no external
    knowledge, no fabricated labs/meds. Each retrieved fact gets a short id
    (F1, F2, ...).
  * The model must cite, for every factual claim, the ids of the facts that
    support it. It may not invent ids.
  * check_faithfulness() asserts every cited id exists, every factual claim is
    cited, and every number in a claim appears among its cited facts' values.

Graph: retrieve -> summarize -> verify.

Note on leakage: retrieval is bounded at the index discharge (period_end), the
same cutoff Stage 2 uses, so the abstract never sees post-discharge data.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, TypedDict

from pydantic import BaseModel, Field

import config
from warehouse import get_warehouse

NUM_RE = re.compile(r"\d+(?:\.\d+)?")


# ---------- structured output schema ----------

class Claim(BaseModel):
    statement: str = Field(description="A single factual statement about this patient.")
    evidence_fact_ids: list[str] = Field(
        description="IDs (e.g. 'F3') of the provided patient facts that support this "
                    "statement. Every claim must cite at least one provided fact id. "
                    "Do NOT invent ids or cite facts not in the list."
    )


class RiskAbstract(BaseModel):
    key_risk_factors: list[Claim] = Field(
        description="Factors from this patient's record that raise readmission risk.")
    contradictory_signals: list[Claim] = Field(
        description="Reassuring or conflicting signals in this patient's record.")
    suggested_followup: list[str] = Field(
        description="Actionable post-discharge follow-up recommendations. These are "
                    "recommendations, not claims about existing data.")


# ---------- retrieval ----------

@dataclass
class Fact:
    id: str
    kind: str          # condition | observation | medication | encounter | demographic
    text: str          # human-readable, shown to the model
    numbers: list[float] = field(default_factory=list)
    codes: list[str] = field(default_factory=list)


def build_patient_context(wh, encounter_id: str) -> tuple[dict, list[Fact]]:
    """Gather the index encounter's patient facts, bounded at discharge."""
    enc = wh.query(
        "SELECT * FROM encounter WHERE encounter_id = "
        f"'{encounter_id}'"
    )
    if enc.empty:
        raise ValueError(f"encounter {encounter_id} not found")
    e = enc.iloc[0]
    pid, cutoff = e["patient_id"], e["period_end"]
    pat = wh.query(f"SELECT * FROM patient WHERE patient_id = '{pid}'").iloc[0]

    facts: list[Fact] = []
    n = [0]

    def add(kind, text, numbers=(), codes=()):
        n[0] += 1
        facts.append(Fact(f"F{n[0]}", kind, text, list(numbers), [str(c) for c in codes]))

    # demographics + encounter
    import pandas as pd
    age = int((pd.Timestamp(cutoff) - pd.Timestamp(pat["birth_date"])).days / 365.25)
    los = max((e["period_end"] - e["period_start"]).total_seconds() / 86400.0, 0)
    add("demographic", f"Age {age} years, sex {pat['gender']}.", numbers=[age])
    add("encounter", f"Index inpatient admission, length of stay {los:.1f} days "
                     f"(type: {e['type_text']}).", numbers=[round(los, 1)])

    # conditions with onset <= discharge
    conds = wh.query(f"""
        SELECT code, code_display, onset_datetime FROM condition
        WHERE patient_id='{pid}' AND onset_datetime <= TIMESTAMP '{cutoff}'
          AND code_display IS NOT NULL
        ORDER BY onset_datetime""")
    seen = set()
    for _, c in conds.iterrows():
        if c["code"] in seen:
            continue
        seen.add(c["code"])
        add("condition", f"Diagnosis: {c['code_display']} (SNOMED {c['code']}).",
            codes=[c["code"]])

    # recent key observations (<= discharge): BP, creatinine, BNP
    labels = {"8480-6": "Systolic BP", "8462-4": "Diastolic BP",
              "2160-0": "Serum creatinine", "38483-4": "Blood creatinine",
              "33762-6": "NT-proBNP"}
    for code, label in labels.items():
        o = wh.query(f"""
            SELECT value_num, value_unit, effective_datetime FROM observation
            WHERE patient_id='{pid}' AND code='{code}' AND value_num IS NOT NULL
              AND effective_datetime <= TIMESTAMP '{cutoff}'
            ORDER BY effective_datetime DESC LIMIT 1""")
        if not o.empty and o["value_num"][0] is not None:
            v = float(o["value_num"][0]); unit = o["value_unit"][0] or ""
            add("observation", f"{label}: {v:g} {unit}".strip() + ".", numbers=[round(v, 2)])

    # distinct medications active at discharge (last 90d)
    meds = wh.query(f"""
        SELECT DISTINCT code_display FROM medication_request
        WHERE patient_id='{pid}' AND authored_on <= TIMESTAMP '{cutoff}'
          AND authored_on >= TIMESTAMP '{cutoff}' - INTERVAL 90 DAY
          AND code_display IS NOT NULL""")
    for _, m in meds.iterrows():
        add("medication", f"Active medication at discharge: {m['code_display']}.")

    meta = {"patient_id": pid, "encounter_id": encounter_id,
            "discharge": str(cutoff), "age": age, "length_of_stay_days": round(los, 2)}
    return meta, facts


def facts_block(facts: list[Fact]) -> str:
    return "\n".join(f"[{f.id}] ({f.kind}) {f.text}" for f in facts)


# ---------- faithfulness check (programmatic; no LLM) ----------

def check_faithfulness(abstract: RiskAbstract, facts: list[Fact]) -> dict:
    by_id = {f.id: f for f in facts}
    valid_ids = set(by_id)
    unfaithful = []

    def check_claim(claim: Claim, section: str):
        cited = claim.evidence_fact_ids
        problems = []
        bad_ids = [i for i in cited if i not in valid_ids]
        if bad_ids:
            problems.append(f"cites non-existent fact ids {bad_ids}")
        if not cited:
            problems.append("no evidence cited")
        # numeric hallucination guard: every number in the statement must be
        # supported by a cited fact — either its extracted numeric value or a
        # number appearing in the fact's text (e.g. "Body mass index 30+").
        cited_nums = set()
        for i in cited:
            if i in by_id:
                cited_nums.update(round(x, 2) for x in by_id[i].numbers)
                cited_nums.update(round(float(t), 2) for t in NUM_RE.findall(by_id[i].text))
        for tok in NUM_RE.findall(claim.statement):
            val = round(float(tok), 2)
            if val not in cited_nums and int(val) not in {int(x) for x in cited_nums}:
                problems.append(f"number {tok} not supported by cited facts")
        if problems:
            unfaithful.append({"section": section, "statement": claim.statement,
                               "evidence_fact_ids": cited, "problems": problems})

    for c in abstract.key_risk_factors:
        check_claim(c, "key_risk_factors")
    for c in abstract.contradictory_signals:
        check_claim(c, "contradictory_signals")

    n_claims = len(abstract.key_risk_factors) + len(abstract.contradictory_signals)
    return {
        "n_factual_claims": n_claims,
        "n_unfaithful": len(unfaithful),
        "unfaithful": unfaithful,
        "passed": len(unfaithful) == 0,
    }


# ---------- LangGraph agent ----------

SYSTEM = (
    "You are a clinical summarization assistant for a cardiovascular readmission-risk "
    "tool. You are given ONLY a single patient's own FHIR-derived facts, each with an "
    "id like [F1]. Produce a concise risk abstract.\n"
    "STRICT RULES:\n"
    "1. Use ONLY the provided facts. Never introduce diagnoses, labs, medications, or "
    "numbers that are not in the list.\n"
    "2. Every factual claim MUST cite the ids of the facts that support it via "
    "evidence_fact_ids. Do not invent ids.\n"
    "3. Prefer describing findings qualitatively; if you state a number it must come "
    "verbatim from a cited fact.\n"
    "4. suggested_followup are recommendations (not claims about existing data)."
)


class AgentState(TypedDict, total=False):
    encounter_id: str
    meta: dict
    facts: list
    abstract: RiskAbstract
    faithfulness: dict


def _make_llm():
    """Build the chat LLM for the configured provider. Structured output is
    obtained via .with_structured_output(), so the rest of the agent (grounding,
    faithfulness) is provider-independent."""
    provider = config.AGENT_PROVIDER
    if not config.agent_key_present():
        raise RuntimeError(
            f"No credential for AGENT_PROVIDER={provider!r}. Set "
            f"{'GEMINI_API_KEY' if provider == 'google' else 'ANTHROPIC_API_KEY'} in .env.")
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=config.AGENT_MODEL, temperature=0,
                                      google_api_key=config.GEMINI_API_KEY)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=config.AGENT_MODEL, max_tokens=2048, timeout=90,
                             api_key=config.ANTHROPIC_API_KEY)
    raise ValueError(f"Unknown AGENT_PROVIDER={provider!r} (use google|anthropic)")


def build_graph(wh):
    from langgraph.graph import END, START, StateGraph

    def retrieve(state: AgentState) -> AgentState:
        meta, facts = build_patient_context(wh, state["encounter_id"])
        return {"meta": meta, "facts": facts}

    def summarize(state: AgentState) -> AgentState:
        llm = _make_llm().with_structured_output(RiskAbstract)
        prompt = (f"Patient facts:\n{facts_block(state['facts'])}\n\n"
                  "Write the risk abstract now, citing evidence_fact_ids for every claim.")
        abstract = llm.invoke([("system", SYSTEM), ("human", prompt)])
        return {"abstract": abstract}

    def verify(state: AgentState) -> AgentState:
        return {"faithfulness": check_faithfulness(state["abstract"], state["facts"])}

    g = StateGraph(AgentState)
    g.add_node("retrieve", retrieve)
    g.add_node("summarize", summarize)
    g.add_node("verify", verify)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "summarize")
    g.add_edge("summarize", "verify")
    g.add_edge("verify", END)
    return g.compile()


def summarize_patient(encounter_id: str, wh=None) -> dict:
    """Run the agent for one index encounter. Returns a JSON-able dict."""
    own = wh is None
    wh = wh or get_warehouse()
    try:
        graph = build_graph(wh)
        result = graph.invoke({"encounter_id": encounter_id})
        a: RiskAbstract = result["abstract"]
        return {
            "encounter_id": encounter_id,
            "meta": result["meta"],
            "abstract": a.model_dump(),
            "faithfulness": result["faithfulness"],
            "source_facts": [{"id": f.id, "kind": f.kind, "text": f.text} for f in result["facts"]],
        }
    finally:
        if own:
            wh.close()


if __name__ == "__main__":
    import json
    import sys

    with get_warehouse() as wh:
        if len(sys.argv) > 1:
            eid = sys.argv[1]
        else:
            eid = wh.query("SELECT encounter_id FROM encounter WHERE class_code='IMP' LIMIT 1")["encounter_id"][0]
        out = summarize_patient(eid, wh)
    print(json.dumps(out, indent=2))
