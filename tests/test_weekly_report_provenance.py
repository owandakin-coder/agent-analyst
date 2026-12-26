"""Exercise actual archive report consumers without fetching or notifying."""
import copy
import json

import pandas as pd
import pytest

from discovery import run_weekly


@pytest.fixture(autouse=True)
def no_notification(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Formatting must not send notifications")
    monkeypatch.setattr(run_weekly, "send_operator_alert", forbidden)


def frame(populated):
    return (pd.DataFrame({"account": [.0125], "SPY": [.0177]},
                         index=pd.to_datetime(["2026-12-25"]))
            if populated else pd.DataFrame())


@pytest.mark.parametrize("status", ["OK", "WATCH", "BROKEN", "INSUFFICIENT_DATA"])
@pytest.mark.parametrize("populated", [False, True])
def test_markdown_distinguishes_archive_metrics_from_verified_strategy(status, populated):
    values = frame(populated)
    lessons = {"trades": 446, "net_pnl": -9921.39, "win_rate": .3744}
    decay = {"status": status, "reasons": ["diagnostic reason"]}
    original = copy.deepcopy((lessons, decay))
    report = run_weekly.render("2026-12-26", values, values, values, lessons, decay,
                               {"predictions": 400, "resolved": 0}, {}, {"matched": 3})
    assert "אינם מופרדים כאן לפי חשבון, חיבור או גרסת אסטרטגיה" in report
    assert "פעילות ידנית והעברות כספים" in report
    assert "אינם תשואה מתואמת לתזרימים" in report
    assert "שלמות העמלות לא אומתה" in report
    assert report.index("ללא אימות רווח אסטרטגיה") < report.index("## יומי")
    assert f"מצב אבחון: **{status}**" in report
    assert "גם OK אינו אימות תקינות האסטרטגיה" in report
    assert "לפני עמלות" in report and "אינו כולל שיערוך החזקות פתוחות" in report
    assert "net_pnl הוא שם שדה היסטורי" in report
    assert "האם האסטרטגיה עדיין מתנהגת כצפוי?" not in report
    assert "diagnostic reason" in report
    assert json.dumps(lessons, indent=1, ensure_ascii=False) in report
    assert (lessons, decay) == original
    if populated:
        assert "2026-12-25" in report and "+1.25%" in report and "+1.77%" in report
        assert "תקופה שטרם הסתיימה" in report
    else:
        assert "אין עדיין מספיק נתונים" in report
        assert "+1.25%" not in report


@pytest.mark.parametrize("status", ["OK", "WATCH", "BROKEN", "INSUFFICIENT_DATA"])
@pytest.mark.parametrize("populated", [False, True])
def test_operator_notice_retains_values_and_explains_archive_scope(status, populated):
    values = frame(populated)
    decay = {"status": status, "reasons": ["diagnostic reason"]}
    card = {"predictions": 400, "resolved": 0}
    shadow = {"forward": {"counted": 4, "difference_usd": -12.5}}
    original = copy.deepcopy((decay, card, shadow))
    text = "\n".join(run_weekly.operator_summary("2026-12-26", values, decay, card, shadow))
    assert "Unscoped logs may mix accounts, connections, configurations, manual activity and transfers" in text
    assert "not cashflow-adjusted" in text and "fees and strategy profit remain unverified" in text
    assert f"Archive equity diagnostic: {status}" in text
    assert "not strategy validation or model release approval" in text
    assert "Strategy status:" not in text
    assert "Predictions 400, resolved 0" in text and "4 exits" in text
    assert text.endswith("diagnostic reason")
    assert (decay, card, shadow) == original
    if populated:
        assert "may be partial" in text and "account +1.25%" in text and "SPY +1.77%" in text
    else:
        assert "Latest archived week bucket" not in text
