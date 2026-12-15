import numpy as np

from monitor import check_drift, load_reference, psi, retrain_decision


def test_no_drift_on_reference_sample():
    ref = load_reference()
    cur = {k: v[:300] for k, v in ref.items()}      # a sample of the reference itself
    alert, det = check_drift(ref, cur)
    assert not alert, det


def test_drift_on_shifted_inputs():
    ref = load_reference()
    cur = {"mean": ref["mean"][:300] + 0.15, "std": ref["std"][:300]}
    alert, det = check_drift(ref, cur)
    assert alert and det["mean"]["alert"]


def test_psi_zero_for_same_distribution():
    a = np.random.default_rng(0).normal(size=5000)
    assert psi(a, a) < 1e-6


def day(alert, acc=None):
    return dict(drift_alert=alert, accuracy=acc)


def test_retrain_after_3_consecutive_drift_days():
    assert retrain_decision([day(True), day(True)])[0] is False
    assert retrain_decision([day(True), day(True), day(True)])[0] is True
    assert retrain_decision([day(True), day(True), day(False), day(True)])[0] is False


def test_retrain_on_accuracy_drop():
    assert retrain_decision([day(False, 0.90)], ref_accuracy=0.918)[0] is False
    assert retrain_decision([day(False, 0.86)], ref_accuracy=0.918)[0] is True