from artic_gap.report.render import credibility_summary


def test_credibility_keeps_sources_and_metric_families_separate():
    def row(metric, rating):
        return ["site", "driver", metric, 1, None, "", rating]

    report = credibility_summary(
        {
            "Recorded data": [row("gap", "green"), row("entry", "amber"), row("circ", "amber")],
            "Simulated stress tests": [row("gap", "red"), row("gap", "red")],
            "UK site": [row("entry", "red")],
        }
    )
    _, observed, stress, uk = report.split("### ")
    assert "| Gap acceptance | 1 | 0 | 0 |" in observed
    assert "| Speed | 0 | 2 | 0 |" in observed
    assert "| Gap acceptance | 0 | 0 | 2 |" in stress and "Speed" not in stress
    assert "| Speed | 0 | 0 | 1 |" in uk and "Gap acceptance" not in uk
