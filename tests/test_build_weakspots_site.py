import json

from scripts.build_weakspots_site import build


def test_build_keeps_only_totals(tmp_path):
    row = {"speakers": 3, "n_real": 10, "n_fake": 12, "unsure_rate": 0.1, "eer": 0.2, "eer_ci_low": 0.1,
           "eer_ci_high": 0.3, "missed_fake_rate": 0.25, "missed_fake_low": 0.1, "missed_fake_high": 0.5,
           "false_alarm_rate": 0.1, "false_alarm_low": 0.0, "false_alarm_high": 0.4}
    (tmp_path / "weakspots.json").write_text(json.dumps({
        "cutoffs": {"v2": {"threshold": -3.6}},
        "indian": [{"group": "Everything (rule a1)", "version": "v2", **row},
                   {"group": "Tool: piper", "version": "v2", **row}, {"group": "unknown", "version": "v2", **row}],
        "outside": [{"benchmark": "mlaad_tiny_en", "part": "all", "version": "v2", **row}],
        "attacks": [{"version": "v2", "attack": "eot", "direction": "fake to real", "after": "none", "levels": "60,50",
                     "mean_fooled": 0.5, "mean_unsure": 0.1, "clips": 40, "fooled_60": 0.2, "fooled_50": 0.8}]}))
    side = {"n_real": 5, "n_fake": 5, "eer": 0.1, "missed_fake_rate": 0.1, "false_alarm_rate": 0.2, "unsure_rate": 0.0}
    (tmp_path / "attacks" / "v2").mkdir(parents=True)
    (tmp_path / "attacks" / "v2" / "defence.json").write_text(json.dumps(
        {"passes": 8, "tests": [{"test": "in_the_wild_test", "plain": side, "defended": side}]}))
    data = build(tmp_path)
    assert [r["title"] for r in data["indian"]] == ["All test clips", "Piper (never trained on)"]
    assert data["indian"][0]["eer"] == 0.2 and data["indian"][0]["falseAlarmsHigh"] == 0.4
    assert data["outside"][0]["title"] == "MLAAD, English"
    assert data["attacks"][0]["levels"] == {"60": 0.2, "50": 0.8} and data["attacks"][0]["direction"] == "fakeToReal"
    assert data["defence"][0]["defended"]["falseAlarms"] == 0.2
    assert "file" not in json.dumps(data) and "speaker\"" not in json.dumps(data)
