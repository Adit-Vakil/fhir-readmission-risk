"""Stage 4 tests: the agent's abstract must be faithful to the patient's source
facts. check_faithfulness() is tested deterministically (no API key needed); the
live agent is exercised on a held-out sample only when ANTHROPIC_API_KEY is set."""
import os

import pytest

import config
from agent import Claim, Fact, RiskAbstract, check_faithfulness


FACTS = [
    Fact("F1", "demographic", "Age 72 years, sex male.", numbers=[72]),
    Fact("F2", "condition", "Diagnosis: Chronic congestive heart failure (SNOMED 88805009).",
         codes=["88805009"]),
    Fact("F3", "observation", "NT-proBNP: 1200 pg/mL.", numbers=[1200.0]),
]


def test_faithful_abstract_passes():
    abstract = RiskAbstract(
        key_risk_factors=[
            Claim(statement="Established heart failure raises readmission risk.",
                  evidence_fact_ids=["F2"]),
            Claim(statement="Elevated NT-proBNP of 1200 pg/mL indicates volume overload.",
                  evidence_fact_ids=["F3"]),
        ],
        contradictory_signals=[],
        suggested_followup=["Cardiology follow-up within 7 days."],
    )
    report = check_faithfulness(abstract, FACTS)
    assert report["passed"] is True
    assert report["n_unfaithful"] == 0


def test_fabricated_fact_id_is_caught():
    abstract = RiskAbstract(
        key_risk_factors=[Claim(statement="Has diabetes.", evidence_fact_ids=["F9"])],
        contradictory_signals=[], suggested_followup=[])
    report = check_faithfulness(abstract, FACTS)
    assert report["passed"] is False
    assert any("non-existent" in p for u in report["unfaithful"] for p in u["problems"])


def test_uncited_claim_is_caught():
    abstract = RiskAbstract(
        key_risk_factors=[Claim(statement="High risk patient.", evidence_fact_ids=[])],
        contradictory_signals=[], suggested_followup=[])
    report = check_faithfulness(abstract, FACTS)
    assert report["passed"] is False
    assert any("no evidence" in p for u in report["unfaithful"] for p in u["problems"])


def test_hallucinated_number_is_caught():
    # cites a real fact but states a number that fact does not contain
    abstract = RiskAbstract(
        key_risk_factors=[Claim(statement="NT-proBNP was 9999 pg/mL.",
                                evidence_fact_ids=["F3"])],
        contradictory_signals=[], suggested_followup=[])
    report = check_faithfulness(abstract, FACTS)
    assert report["passed"] is False
    assert any("9999" in p for u in report["unfaithful"] for p in u["problems"])


@pytest.mark.skipif(not config.agent_key_present(),
                    reason="no agent LLM credential set; skipping live agent test")
def test_live_agent_faithful_on_held_out_sample(wh):
    """Held-out sample: run the real agent on a few index encounters and assert
    every abstract passes the programmatic faithfulness check."""
    from agent import summarize_patient

    eids = list(wh.query(
        "SELECT encounter_id FROM encounter WHERE class_code='IMP' "
        "ORDER BY encounter_id LIMIT 3")["encounter_id"])
    assert eids, "no inpatient encounters to sample"
    for eid in eids:
        out = summarize_patient(eid, wh)
        assert out["faithfulness"]["passed"], (
            f"agent produced unfaithful abstract for {eid}: "
            f"{out['faithfulness']['unfaithful']}")
        # sanity: abstract is non-empty and grounded in provided facts
        assert out["abstract"]["key_risk_factors"], "empty risk factors"
