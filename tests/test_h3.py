from datetime import date, timedelta

import numpy as np

from tjale import detect as dt
from tjale import h3


def _table(alert, sign=None):
    # 40 segments, each seen by two ascending tracks (pA, pB) and one descending (pD)
    n = 40
    prod = np.array(["explorer_A1"] * n + ["explorer_A2"] * n + ["explorer_D1"] * n)
    seg = np.tile([f"s{i}" for i in range(n)], 3)
    return h3.AlertTable(prod, seg, np.array([p[9] for p in prod]),
                         np.array(["rail"] * (3 * n)), np.array(["b"] * (3 * n)),
                         np.asarray(alert, dtype=bool), sign)


def test_ordered_pairs_same_and_opposite_direction():
    tab = _table(np.zeros(120))
    i, j = h3.ordered_pairs(tab, same_direction=True)
    assert len(i) == 80  # 40 segments × (A1→A2, A2→A1)
    assert all(tab.direction[i] == tab.direction[j])
    io, jo = h3.ordered_pairs(tab, same_direction=False)
    assert len(io) == 160  # A1↔D1, A2↔D1, both orders
    assert all(tab.direction[io] != tab.direction[jo])


def test_agreement_counts_partner_alerts_and_signs():
    alert = np.zeros(120, dtype=bool)
    alert[[0, 1, 40]] = True  # s0 on A1 and A2; s1 on A1 only
    tab = _table(alert)
    i, j = h3.ordered_pairs(tab)
    assert h3.agreement(tab.alert, i, j) == 2 / 3
    sign = np.ones(120)
    sign[40] = -1
    assert h3.agreement(tab.alert, i, j, sign) == 0.0


def test_permutation_detects_shared_alerts_but_not_independent_ones():
    rng = np.random.default_rng(0)
    shared = rng.random(40) < 0.3
    alert = np.concatenate([shared, shared, rng.random(40) < 0.3])
    r = h3.permutation_test(_table(alert), *h3.ordered_pairs(_table(alert)),
                            np.array(["rail"] * 120), n_perm=300)
    assert r["agreement"] == 1.0 and r["p"] < 0.01
    indep = np.concatenate([rng.random(40) < 0.3, rng.random(40) < 0.3, np.zeros(40)])
    r = h3.permutation_test(_table(indep), *h3.ordered_pairs(_table(indep)),
                            np.array(["rail"] * 120), n_perm=300)
    assert r["p"] > 0.05
    # the shuffle keeps each product's alert count
    assert r["n_alerts"] == int(indep[:80].sum())


def _tracks(n=30, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for k, (pid, first) in enumerate((("explorer_A1-x", date(2021, 3, 1)),
                                      ("explorer_A2-x", date(2021, 3, 4)))):
        dates, d = [], first
        while d <= date(2025, 11, 1):
            if 3 <= d.month <= 11:
                dates.append(d)
            d += timedelta(days=12)
        st = dt.SegTrack(pid, [f"s{i}" for i in range(n)], np.arange(n) * 100.0,
                         np.zeros(n), dates, dt.draw_t0(dates, n, np.random.default_rng(k)),
                         kinds=["rail"] * n)
        st.R["B1"] = rng.normal(0, 1.0, (n, len(dates)))
        out.append(st)
    return out


def test_confirmation_rule_has_fewer_false_alarms_and_needs_more_signal():
    conf = h3.confirmation(_tracks())
    one, two = conf[1], conf[2]
    assert len(one.keys) == 30 and np.array_equal(one.keys, two.keys)
    assert (two.alarms <= one.alarms).all()
    for dv in dt.DV:
        assert (two.detected[dv] <= one.detected[dv]).all()
    # a 40 mm/yr change on both tracks is found by both at a moderate threshold
    h_i = np.searchsorted(dt.H_GRID["D2"], 20.0)
    assert two.detected[40.0][:, h_i].mean() > 0.9
