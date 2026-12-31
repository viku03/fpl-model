"""The simple model (fpl/simple.py) and its blend, on made-up players."""
import numpy as np
import pandas as pd
import pytest

from fpl import simple


def matches(weeks=12, players=40, season="2025-26", seed=0):
    rng, rows = np.random.default_rng(seed), []
    for gw in range(1, weeks + 1):
        for i in range(players):
            starter = i % 2 == 0
            # starters sometimes come off early or miss out, and substitutes sometimes start
            usual, odd = ((90, 45, 0), (0.8, 0.1, 0.1)) if starter else ((0, 20, 75), (0.4, 0.5, 0.1))
            m = int(rng.choice(usual, p=odd))
            goals = int(m and rng.random() < 0.02 * (i % 10))
            rows.append(dict(season=season, GW=gw, element=i, code=i, pos=i % 4 + 1, fixture=gw * 100 + i // 20,
                             kickoff_time=f"2025-09-{gw:02d}T15:00:00Z", minutes=m, goals_scored=goals, assists=0,
                             xg=0.02 * (i % 10) * m / 90, xa=0.05, bonus=0, saves=0, cards=0, bps=10, dc=0.0,
                             total_points=2 * (m >= 60) + 4 * goals, points=2 * (m >= 60) + 4 * goals,
                             goals_for=1.4, goals_against=1.2, price=4.5 + i % 10 / 2, owned=0.1, bought=0.02, sold=0.02))
    return pd.DataFrame(rows)


def ask(gw, players=40, **over):
    return pd.DataFrame([dict(season="2025-26", GW=gw, deadline_gw=gw, element=i, code=i, pos=i % 4 + 1, fixture=1,
                              kickoff_time="2025-10-20T15:00:00Z", price=4.5 + i % 10 / 2, owned=0.1, bought=0.02,
                              sold=0.02, **(dict(goals_for=1.4, goals_against=1.2) | over)) for i in range(players)])


def test_form_never_uses_the_match_itself_or_later_ones():
    d = matches()
    changed = d.copy()
    changed.loc[changed.GW >= 8, ["minutes", "xg", "points"]] = [0, 5.0, 30]
    a, b = simple.add_form(d), simple.add_form(changed)
    early = a.GW <= 8  # the form shown for GW8 is from before GW8
    pd.testing.assert_frame_equal(a.loc[early, simple.FORM], b.loc[early, simple.FORM])
    assert not np.allclose(a.loc[a.GW == 9, "min_fast"], b.loc[b.GW == 9, "min_fast"])


def test_both_matches_of_a_double_get_the_same_form():
    d = matches(players=4)
    d.loc[d.GW == 6, "GW"] = 5
    f = simple.add_form(d)
    two = f[(f.GW == 5) & (f.element == 0)]
    assert len(two) == 2 and two[simple.FORM].iloc[0].equals(two[simple.FORM].iloc[1])


def test_points_follow_minutes_and_the_fixture_in_the_order_asked():
    d = matches()
    base = simple.predict(d, ask(13))
    assert base[::2].mean() > base[1::2].mean() + 0.5  # starters over substitutes
    order = ask(13).sample(frac=1, random_state=1)
    assert np.allclose(simple.predict(d, order), base[order.element.to_numpy()])
    easy = simple.predict(d, ask(13, goals_for=2.8, goals_against=0.4))
    scorers = [i for i in range(0, 40, 2) if i % 10 >= 6]
    assert (easy[scorers] > base[scorers]).all() and (base >= 0).all()


def test_transfers_early_in_the_week_are_scaled_to_a_full_week():
    """On a Thursday only half the transfers are in, which read as nobody wanting anyone."""
    played = pd.DataFrame([dict(season="2026-27", GW=g, element=i, selected=1500, transfers_in=60)
                           for g in range(1, 7) for i in range(10)])  # 1,000 managers x 15 players, 0.6 transfers each
    els = [dict(id=i, now_cost=50, selected_by_percent="15.0", transfers_in_event=30, transfers_out_event=10)
           for i in range(10)]
    up = simple.live_crowd(pd.DataFrame({"element": [3]}), played, els, 1000)
    assert up.price[0] == 5.0 and up.owned[0] == pytest.approx(0.15)
    assert up.bought[0] == pytest.approx(30 * 2 / (150 + 20000)) and up.sold[0] == pytest.approx(10 * 2 / 20150)
    full = [dict(e, transfers_in_event=90) for e in els]  # a busy week is left as it is
    assert simple.live_crowd(pd.DataFrame({"element": [3]}), played, full, 1000).bought[0] == pytest.approx(90 / 20150)


@pytest.mark.needs_data
def test_saved_predictions_are_the_blend():
    from fpl.model import SHARE
    d = pd.read_csv("data/predictions_detail.csv")
    if "simple" not in d:
        pytest.skip("saved predictions are from before the blend: run ./run.sh")
    assert np.allclose(d.pred, SHARE * d.simple + (1 - SHARE) * d.main, atol=1e-6)
    assert d.simple.notna().all() and np.corrcoef(d.simple, d.main)[0, 1] > 0.9
