"""Stage 2 tests: the core assertion is that NO feature draws on a timestamp
after the label window start (index discharge). This is enforced two ways:
the cohort module's own leakage_check(), and an independent recomputation here
straight from the warehouse."""
import pandas as pd
import pytest

import cohort
from cohort import FEATURE_COLUMNS
from warehouse import get_warehouse


@pytest.fixture(scope="module")
def built():
    with get_warehouse() as wh:
        tbl = cohort._load(wh)
    idx = cohort.add_label(cohort.build_index(tbl), tbl)
    feats, contrib = cohort.build_features(idx, tbl)
    return {"tbl": tbl, "index": idx, "feats": feats, "contrib": contrib}


def test_leakage_check_passes_as_assertion(built):
    # raises AssertionError if any feature timestamp is post-window
    report = cohort.leakage_check(built["index"], built["contrib"])
    assert report["passed"] is True
    assert report["n_timestamp_violations"] == 0


def test_no_feature_timestamp_after_window_start(built):
    """Independent restatement: every contributing timestamp <= period_end."""
    for row in built["contrib"]:
        end = row["period_end"]
        for src, ts in row["timestamps"].items():
            if src == "period_end_window" or pd.isna(ts):
                continue
            assert ts <= end, f"{src} leaked: {ts} > window start {end}"


def test_index_encounter_excluded_from_prior_count(built):
    """The index encounter must never count toward its own prior-encounter feature."""
    tbl, idx = built["tbl"], built["index"]
    enc = tbl["encounter"]
    feats = built["feats"].set_index("encounter_id")
    for _, i in idx.head(50).iterrows():
        pe = enc[enc["patient_id"] == i["patient_id"]]
        # recompute prior count independently, explicitly dropping the index enc
        prior = pe[(pe["encounter_id"] != i["encounter_id"]) &
                   (pe["period_start"] < i["period_start"]) &
                   (pe["period_start"] >= i["period_start"] - cohort.LOOKBACK)]
        assert feats.loc[i["encounter_id"], "prior_encounter_count_1yr"] == len(prior)


def test_readmission_strictly_after_discharge(built):
    """Independent label check straight from encounters: any positive label has a
    real inpatient encounter starting after discharge and within the window."""
    tbl = built["tbl"]
    enc = tbl["encounter"]
    imp = enc[enc["class_code"] == "IMP"]
    idx = built["index"]
    for _, i in idx[idx["readmit_30d"] == 1].iterrows():
        later = imp[(imp["patient_id"] == i["patient_id"]) &
                    (imp["encounter_id"] != i["encounter_id"]) &
                    (imp["period_start"] > i["period_end"]) &
                    (imp["period_start"] <= i["period_end"] + cohort.WINDOW)]
        assert not later.empty, "positive label without a qualifying readmission"


def test_feature_frame_wellformed(built):
    feats = built["feats"]
    assert list(feats.columns[2:]) == FEATURE_COLUMNS
    assert feats["age_years"].between(0, 120).all()
    assert (feats["length_of_stay_days"] >= 0).all()
    assert (feats["prior_encounter_count_1yr"] >= 0).all()


def test_labels_binary_and_present(cohort_df):
    assert set(cohort_df["readmit_30d"].unique()).issubset({0, 1})
    assert cohort_df["readmit_30d"].notna().all()
    assert 0 < cohort_df["readmit_30d"].mean() < 1  # not degenerate
