"""Explicit-dropout head and MC-Dropout switch:  python -m pytest tests -q

Regression test for the bug of the JIIM version: timm's ``drop_rate`` is
functional dropout, so ``enable_mc_dropout`` found 0 modules and "MC" passes
were deterministic.
"""
import pytest
import torch
import torch.nn as nn

timm = pytest.importorskip("timm")

from cxrrel.models import (_classifier_path, build_model, enable_mc_dropout,  # noqa: E402
                           upgrade_state_dict)

BACKBONES = ["resnet50", "densenet121", "efficientnet_b4", "swin_small_patch4_window7_224"]


def _x(name, n=2):
    torch.manual_seed(0)
    size = 224 if name.startswith("swin") else 64
    return torch.randn(n, 3, size, size)


@pytest.mark.parametrize("name", BACKBONES)
def test_head_has_explicit_dropout(name):
    m = build_model(name, pretrained=False, dropout=0.3)
    drops = [d for d in m.modules() if isinstance(d, nn.Dropout) and d.p > 0]
    assert len(drops) == 1 and drops[0].p == pytest.approx(0.3)
    assert enable_mc_dropout(m) == 1


def test_mc_passes_differ_eval_passes_equal():
    m = build_model("resnet50", pretrained=False, dropout=0.3)
    x = _x("resnet50")
    with torch.no_grad():
        m.eval()
        e1, e2 = m(x), m(x)
        assert torch.equal(e1, e2), "eval mode must be deterministic"
        assert enable_mc_dropout(m) >= 1
        s1, s2 = m(x), m(x)
    assert not torch.allclose(s1, s2), "two MC-Dropout passes must differ"
    # BatchNorm statistics stay frozen in MC mode
    assert all(not b.training for b in m.modules() if isinstance(b, nn.BatchNorm2d))


def test_old_checkpoint_layout_loads_and_matches():
    """A checkpoint saved by the previous code (timm head with drop_rate) loads
    into the new model and gives identical eval outputs."""
    torch.manual_seed(1)
    old = timm.create_model("resnet50", pretrained=False, num_classes=1, drop_rate=0.3).eval()
    new = build_model("resnet50", pretrained=False, dropout=0.3).eval()
    state = old.state_dict()
    assert "fc.weight" in state
    new.load_state_dict(upgrade_state_dict(state, _classifier_path(new)))
    x = _x("resnet50")
    with torch.no_grad():
        assert torch.allclose(old(x), new(x), atol=1e-6)


def test_upgrade_is_noop_on_new_layout():
    new = build_model("resnet50", pretrained=False)
    st = new.state_dict()
    assert upgrade_state_dict(st, "fc").keys() == st.keys()


@pytest.mark.parametrize("name", BACKBONES)
def test_features_path_gives_the_same_logits(name):
    """predict.py saves frozen features for R7 from the same forward pass."""
    from cxrrel.predict import forward_with_features
    m = build_model(name, pretrained=False, dropout=0.3).eval()
    x = _x(name)
    with torch.no_grad():
        lg, f = forward_with_features(m, x)
        assert torch.allclose(lg, m(x), atol=1e-5)
    assert f.ndim == 2 and f.shape[0] == x.shape[0]
