import pandas as pd
import pytest

from interviewer_checks import battery_nonresponse


def test_joint_event_and_exact_allocation():
    # One event among two interviews per area. Winning both has probability 1/4.
    df = pd.DataFrame(
        dict(
            who=list("ababac"),
            area=[1, 1, 2, 2, 3, 4],
            x=[None, None, None, 1, 1, None],
            y=[None, 1, None, 1, 1, None],
            ref=[1] * 6,
        )
    )
    t = battery_nonresponse(df, ["x", "y"], "who", "area", reference="ref").set_index("who")
    assert t.loc["a", "p_value"] == pytest.approx(0.25)
    assert t.loc["a", "p_adjusted"] == pytest.approx(0.5)
    assert t.loc["a", "share"] == pytest.approx(2 / 3)
    assert t.loc["a", "tested_share"] == 1
    assert t.loc["a", "expected_share"] == 0.5
    assert t.loc["c", "tested"] == 0
    assert pd.isna(t.loc["c", "p_value"])
    assert not t.loc["c", "flagged"]


def test_reference_changes_numerator_only():
    df = pd.DataFrame(dict(i=[1, 1, 2, 2], x=[None, None, 0, 0], r=[1, None, 1, 1]))
    assert battery_nonresponse(df, ["x"], "i").iloc[0].skipped_all == 2
    t = battery_nonresponse(df, ["x"], "i", reference="r")
    assert t.iloc[0].share == 0.5
    assert t.iloc[0].tested == 2
    for items in ([], ["r"], ["x", "x"]):
        with pytest.raises(ValueError):
            battery_nonresponse(df, items, "i", reference="r")
