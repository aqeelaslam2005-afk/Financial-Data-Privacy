"""Unit tests for the privacy controls. No database needed."""
import copy
import numpy as np
import pytest
import torch
from cryptography.exceptions import InvalidSignature, InvalidTag
from fdp import attacks, config, crypto, data, federation, gate, ledger, secagg, store, training
from fdp.model import build, get_vec

CFG = config.override(config.load(), training={"rounds": 2, "batch_size": 256, "dp_batch_size": 512})


@pytest.fixture(scope="module")
def parts():
    d = data.synthesise(12000, 1)
    X, y = data.encode(d), d.fraud_bool.to_numpy()
    return [(X[i::3], y[i::3]) for i in range(3)]


def test_clipping_matches_opacus(parts):
    from opacus.grad_sample import GradSampleModule
    X, y = torch.from_numpy(parts[0][0][:200]), torch.from_numpy(parts[0][1][:200].astype(np.float32))
    net = build(X.shape[1], [96, 48], 0)
    ours, norms = training.clipped_grad_sum(net, X, y, 0.5)
    gsm = GradSampleModule(copy.deepcopy(net), loss_reduction="sum")
    training.BCE(gsm(X).squeeze(1), y).sum().backward()
    gs = [p.grad_sample for p in gsm.parameters()]
    n = torch.sqrt(sum((g.reshape(len(X), -1) ** 2).sum(1) for g in gs))
    c = (0.5 / (n + 1e-6)).clamp(max=1)
    assert torch.allclose(n, norms, rtol=1e-4)
    for a, g in zip(ours, gs):
        assert torch.allclose(a, torch.einsum("i,i...->...", c, g), atol=1e-5)


def test_clip_norm_is_enforced(parts):
    X, y = torch.from_numpy(parts[0][0][:50]), torch.from_numpy(parts[0][1][:50].astype(np.float32))
    net = build(X.shape[1], [96, 48], 0)
    for i in range(50):
        g, _ = training.clipped_grad_sum(net, X[i:i + 1], y[i:i + 1], 0.1)
        assert torch.sqrt(sum((t ** 2).sum() for t in g)) <= 0.1 + 1e-5


def test_noise_is_added_with_the_calibrated_scale(parts):
    X, y = parts[0]
    c = dict(CFG["training"], clip_norm=1e-9, dp_lr=1.0, momentum=0.0)      # clipping removes the signal
    tr = training.LocalTrainer("b", build(X.shape[1], [96, 48], 0), X, y, c, 1, 0, eps=1)
    tr.clip, tr.steps_per_epoch = 1.0, 1
    tr.X = tr.X * 0
    tr.y = tr.y * 0 + 0.5                                                   # zero gradient at zero logits
    d = tr.run(np.zeros(len(get_vec(tr.net))), 1)
    assert abs(d.std() * tr.q * tr.n / tr.sigma - 1) < 0.05


def test_accountant_reaches_target_epsilon(parts):
    X, y = parts[0]
    for e in (0.5, 2, 8):
        tr = training.LocalTrainer("b", build(X.shape[1], [96, 48], 0), X, y, CFG["training"], 2, 0, eps=e)
        tr.run(get_vec(tr.net), 2)
        assert 0.97 * e <= tr.spent() <= e + 1e-6
        assert tr.delta <= 1 / (10 * tr.n)


def test_masks_cancel_and_hide_single_updates():
    names = ["a", "b", "c", "d", "e"]
    P = {n: secagg.Participant(n) for n in names}
    ident = {n: p.identity for n, p in P.items()}
    adv = {n: p.advertise(3) for n, p in P.items()}
    v = {n: np.random.default_rng(i).normal(size=10000) for i, n in enumerate(names)}
    m = {n: P[n].mask(v[n], 3, adv, ident) for n in names}
    assert np.allclose(secagg.aggregate(m, names), sum(v.values()), atol=1e-8)
    for n in names:
        assert abs(np.corrcoef(secagg.decode(m[n]), v[n])[0, 1]) < 0.05
    four = sum(secagg.encode(v[n]) * 0 + m[n] for n in names[:4])            # any proper subset stays masked
    assert abs(np.corrcoef(secagg.decode(four), sum(v[n] for n in names[:4]))[0, 1]) < 0.05
    with pytest.raises(RuntimeError):
        secagg.aggregate({n: m[n] for n in names[:4]}, names)


def test_tampered_key_advert_is_rejected():
    P = {n: secagg.Participant(n) for n in "ab"}
    adv = {n: p.advertise(0) for n, p in P.items()}
    adv["b"]["pub"] = secagg.Participant("x").advertise(0)["pub"]
    with pytest.raises(InvalidSignature):
        P["a"].mask(np.zeros(4), 0, adv, {n: p.identity for n, p in P.items()})


def test_masking_does_not_change_the_model(parts):
    a, _ = federation.federate(parts, CFG, 1, eps=2, secure=True)
    b, _ = federation.federate(parts, CFG, 1, eps=2, secure=False)
    assert np.allclose(get_vec(a), get_vec(b), atol=1e-4)


def test_runs_are_reproducible(parts):
    a, _ = federation.federate(parts, CFG, 1, eps=2, secure=True)
    b, _ = federation.federate(parts, CFG, 1, eps=2, secure=True)
    assert np.array_equal(get_vec(a), get_vec(b))


def test_no_record_or_label_on_the_bus(parts):
    bus = federation.MessageBus(keep=True)
    federation.federate(parts, CFG, 1, eps=2, secure=True, bus=bus)
    assert {k for _, k, _, _ in bus.payloads} == {"global_model", "key_advert", "masked_update"}
    for X, y in parts:
        for i in range(0, len(X), 400):
            assert not any(X[i].tobytes() in raw for *_, raw in bus.payloads)


def test_unapproved_destination_is_blocked():
    bus = federation.MessageBus()
    with pytest.raises(federation.EgressBlocked):
        bus.send("bank_a", "external_cloud", "update", np.zeros(3))
    assert bus.log[-1]["allowed"] is False


def test_pseudonyms_and_encryption(tmp_path):
    a, b = crypto.KeyVault("bank_a", tmp_path), crypto.KeyVault("bank_b", tmp_path)
    assert a.pseudonym("X1") == a.pseudonym("X1") != b.pseudonym("X1")
    blob = a.encrypt(b"TEST-000000000001", b"ctx")
    assert b"TEST" not in blob and a.decrypt(blob, b"ctx") == b"TEST-000000000001"
    with pytest.raises(InvalidTag):
        b.decrypt(blob, b"ctx")


def test_validation_rejects_bad_rows():
    d = data.synthesise(20, 3)
    d["label_month"] = d.month + 1
    d.loc[0, "customer_age"] = 900
    d.loc[1, "payment_type"] = "ZZ"
    d.loc[2, "label_month"] = -5
    d["income"] = d["income"].astype(float)
    d.loc[3, "income"] = np.nan
    good, bad = store.validate(d)
    assert len(bad) == 4 and len(good) == 16


def test_ledger_check_refuses_bad_entries(parts):
    X, y = parts[0]
    tr = training.LocalTrainer("b", build(X.shape[1], [96, 48], 0), X, y, CFG["training"], 1, 0, eps=2)
    tr.run(get_vec(tr.net), 1)
    row = ledger.entry("R", tr, 2)
    assert ledger.check(row, tr.n, .1) == []
    assert ledger.check({**row, "noise_multiplier": None}, tr.n, .1)
    assert ledger.check({**row, "epsilon": 0.1}, tr.n, .1)
    assert ledger.check({**row, "epsilon_cap": 1}, tr.n, .1)


def test_gate_is_unanimous():
    assert gate.decide({"a": {"passed": True}, "b": {"passed": True}}) == "approved"
    assert gate.decide({"a": {"passed": True}, "b": {"passed": False}}) == "blocked"
    assert gate.decide({}) == "blocked"


def test_loss_attack_detects_an_overfitted_model(parts):
    X, y = parts[0][0][:600], np.random.default_rng(0).integers(0, 2, 600)   # random labels can only be memorised
    net = build(X.shape[1], [96, 48], 0)
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    for _ in range(300):
        opt.zero_grad()
        training.BCE(net(torch.from_numpy(X[:300])).squeeze(1), torch.from_numpy(y[:300].astype(np.float32))).mean().backward()
        opt.step()
    assert attacks.loss_mia(net, (X[:300], y[:300]), (X[300:], y[300:]))["auc"] > 0.8
