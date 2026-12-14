import numpy as np, pandas as pd, pytest
from churn.calibration import Calibrator, expected_calibration_error
from churn.data import load_dataset, SPECS
from churn.drift import detect_drift, psi_numeric
from churn.lifecycle import decide_targets, train_bundle
from churn.profit import CostParams, bayes_threshold, expected_value, max_profit_ranking, oracle_profit, realized_profit
from churn.stats import nadeau_bengio_t

P = CostParams(gamma=0.3, d=10, c=1)


def test_bayes_threshold_is_where_expected_value_crosses_zero():
    for clv in [50, 200, 1000]:
        t = bayes_threshold(clv, P)
        assert abs(expected_value(t, clv, P)) < 1e-9
        assert expected_value(min(t + .05, 1), clv, P) > 0 and expected_value(max(t - .05, 0), clv, P) < 0


def test_higher_clv_lowers_threshold():
    assert bayes_threshold(1000, P) < bayes_threshold(100, P)


def test_oracle_dominates_and_mp_is_best_ranking():
    r = np.random.default_rng(0); y = (r.random(2000) < .25).astype(int); clv = r.uniform(50, 400, 2000); p = np.clip(y * .3 + r.random(2000) * .7, 0, 1)
    assert oracle_profit(y, clv, P) >= max_profit_ranking(y, p, clv, P)[0] >= realized_profit(y, np.zeros(2000, bool), clv, P) == 0


def test_calibration_reduces_ece():
    r = np.random.default_rng(1); true_p = r.random(5000); y = (r.random(5000) < true_p).astype(int); bad = true_p ** 3
    cal = Calibrator().fit(bad[:2500], y[:2500]); assert expected_calibration_error(y[2500:], cal.transform(bad[2500:])) < expected_calibration_error(y[2500:], bad[2500:])


def test_psi_detects_shift_not_noise():
    r = np.random.default_rng(2); a = r.normal(0, 1, 3000)
    assert psi_numeric(a, r.normal(0, 1, 3000)) < 0.05 and psi_numeric(a, r.normal(1.5, 1, 3000)) > 0.25
    ref = pd.DataFrame({"x": a, "c": r.choice(list("ab"), 3000)}); cur = pd.DataFrame({"x": r.normal(2, 1, 3000), "c": r.choice(list("ab"), 3000)})
    assert detect_drift(ref, cur).triggered and "x" in detect_drift(ref, cur).top_features


def test_nadeau_bengio_is_more_conservative_than_naive_t():
    from scipy import stats
    d = np.random.default_rng(3).normal(0.3, 1, 10); _, p_nb = nadeau_bengio_t(d, 800, 200); assert p_nb > stats.ttest_1samp(d, 0).pvalue


@pytest.mark.parametrize("name", ["telco", "bank", "orange"])
def test_end_to_end_on_synthetic(name):
    ds = load_dataset(name, synthetic=True, n_synth=1500)
    assert abs(ds.clv.mean() - 200) < 1e-6 or ds.clv.mean() > 150
    b = train_bundle(ds.X.iloc[:1100], ds.y[:1100], "LR", seed=0)
    p_raw, p_cal, thr, tgt = decide_targets(b, ds.X.iloc[1100:], ds.clv[1100:], P)
    assert len(tgt) == 400 and ((0 <= p_cal) & (p_cal <= 1)).all() and tgt.dtype == bool


def test_survival_clv_properties_and_simulator_truth():
    import numpy as np
    from churn.simulate import SimConfig, simulate
    from churn.survival import HazardModel
    D = simulate(6000, seed=1); assert (D.T1 / D.T0 > 0).all() and D.V0.min() > 0
    m = HazardModel(n_estimators=40, min_child_samples=50, max_train_customers=None, n_jobs=1).fit(D.X, D.duration, D.event)
    S = m.survival(D.X.iloc[:200], 0, 24); assert S.shape == (200, 25) and (S[:, 0] == 1).all() and (np.diff(S, axis=1) <= 1e-9).all()
    v = m.clv(D.X.iloc[:200], D.margin[:200], 0, 24); assert (v > 0).all() and (v <= D.margin[:200] * 24 + 1e-6).all()
    assert np.corrcoef(m.clv(D.X, D.margin, 0, 24), D.V0)[0, 1] > 0.3            # learns something real about lifetime value
