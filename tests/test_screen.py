import pandas as pd
from synthetic import BATTERY, make_survey, questionnaire_items

from interviewer_checks import Screen, screen

FABRICATORS = [3, 17]
COPIERS = [5, 22]


def run(df):
    return screen(
        df,
        "interviewer",
        items=questionnaire_items(df),
        pattern_items=BATTERY,
        area="area",
        treatment="treated",
        outcome="support",
        n_permutations=1999,
    )


def test_clean_survey_raises_few_flags():
    result = run(make_survey(seed=8, areas=20))
    assert isinstance(result, Screen)
    assert result.table["n_flags"].sum() <= 2
    assert (result.table["n_flags"] < 2).all()
    assert "Flagged by two or more checks: none." in result.summary


def test_planted_fabrication_and_copying_rise_to_the_top():
    df = make_survey(
        seed=4, areas=20, interviews_per_interviewer=160, battery_level=1.5, fabricators=FABRICATORS, copiers=COPIERS
    )
    result = run(df)
    table = result.table.set_index("interviewer")
    for who in FABRICATORS:
        assert {"effect", "repetition"} <= set(table.loc[who, "flags"].split(", "))
    for who in COPIERS:
        assert "similarity" in table.loc[who, "flags"]
    assert table.drop(FABRICATORS + COPIERS)["n_flags"].max() <= 1
    assert set(result.table.head(2)["interviewer"]) == set(FABRICATORS)
    assert set(result.results) == {
        "effect_heterogeneity",
        "cluster_influence",
        "assignment_balance",
        "pattern_repetition",
        "straightlining",
        "percent_match",
        "interviewer_similarity",
    }


def test_screen_runs_only_the_checks_the_data_allow():
    df = make_survey(seed=9, areas=5)
    result = screen(df, "interviewer", pattern_items=BATTERY, n_permutations=99)
    assert set(result.results) == {"pattern_repetition", "straightlining"}
    assert "flag_effect" not in result.table and str(result) == result.summary
    assert "shuffled across the survey" in result.summary
    assert "area" not in result.summary


def test_area_changes_response_benchmarks_but_preserves_the_pool_of_duplicate_candidates():
    df = make_survey(areas=2, interviewers_per_area=2, interviews_per_interviewer=20, seed=4)
    df["district"] = df["interviewer"].clip(lower=1)
    df["start"] = df.groupby("interviewer").cumcount() * 45
    df["end"] = df["start"] + 40
    df["day"] = 1

    def check(area):
        return screen(
            df,
            "interviewer",
            items=BATTERY,
            area=area,
            treatment="treated",
            outcome="support",
            start="start",
            end="end",
            date="day",
            n_permutations=99,
        )

    pooled = check(None)
    local = check("district")
    assert "40 of 80 interviews are in areas with multiple interviewers" in local.summary
    for name in ("pattern_repetition", "straightlining", "interviewer_similarity"):
        assert pooled.results[name]["tested"].sum() == 80
        assert local.results[name].set_index("interviewer")["tested"].to_dict() == {0: 20, 1: 20, 2: 0, 3: 0}
    assert "shuffled within treatment arm" in pooled.summary
    assert "shuffled within area and treatment arm" in local.summary
    assert "modal_by_stratum" in local.results["pattern_repetition"]
    assert "near-duplicate search covers all areas" in local.summary
    before = pooled.results["percent_match"]
    after = local.results["percent_match"]
    assert before.attrs["candidate_pairs"] == after.attrs["candidate_pairs"] == 80 * 79 // 2
    assert before["best_partner"].equals(after["best_partner"])
    assert not before["expected_match"].equals(after["expected_match"])
    assert "Checks without adjustment for district: treatment effects, influence, assignment balance, timing." in str(
        local
    )
    for name in ("effect_heterogeneity", "cluster_influence", "assignment_balance", "interview_clock"):
        pd.testing.assert_frame_equal(pooled.results[name], local.results[name], check_exact=True)
        assert pooled.results[name].attrs == local.results[name].attrs


def test_single_interviewer_areas_distinguish_unavailable_comparisons_from_no_flags():
    df = make_survey(areas=3, interviewers_per_area=1, interviews_per_interviewer=10, seed=8)
    result = screen(df, "interviewer", items=BATTERY, area="area", n_permutations=19)
    assert "0 of 30 interviews are in areas with multiple interviewers" in result.summary
    assert "Repetition and straight-lining could not be tested" in result.summary
    assert "No pooled comparison of interviewer similarity was possible" in result.summary
    assert "nan" not in result.summary.lower()
    assert "Checks without adjustment" not in result.summary
    for name in ("pattern_repetition", "straightlining", "interviewer_similarity"):
        assert result.results[name]["p_value"].isna().all()
    assert result.results["percent_match"].attrs["candidate_pairs"] == 30 * 29 // 2


def test_area_with_assignment_only_names_only_the_requested_check():
    df = make_survey(areas=3, interviewers_per_area=1, seed=8)
    result = screen(df, "interviewer", treatment="treated", area="area")
    assert set(result.results) == {"assignment_balance"}
    assert "Checks without adjustment for area: assignment balance." in result.summary
    assert "multiple interviewers" not in result.summary
    assert "shuffled" not in result.summary
