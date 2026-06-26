import pytest

torch = pytest.importorskip("torch")

from contextlift.bias.adapter import build_adapter


def test_adapter_preserves_shape_and_flows_gradients():
    B, T, D = 2, 7, 256
    P, L, V = 4, 5, 100
    adapter = build_adapter(enc_dim=D, ctx_vocab=V, ctx_hidden=D)

    enc_out = torch.randn(B, T, D, requires_grad=True)
    phrases = torch.randint(1, V, (P, L))
    lengths = torch.full((P,), L, dtype=torch.long)

    out = adapter(enc_out, phrases, lengths)
    assert out.shape == (B, T, D)

    out.sum().backward()
    assert enc_out.grad is not None
    # untrained gate starts at 0 -> adapter is (near) identity, by design
    assert torch.allclose(out, enc_out, atol=1e-5)


def test_adapter_changes_output_once_gated():
    B, T, D, V = 1, 4, 128, 50
    adapter = build_adapter(enc_dim=D, ctx_vocab=V, ctx_hidden=D)
    with torch.no_grad():
        adapter.gate.fill_(1.0)
    enc_out = torch.randn(B, T, D)
    phrases = torch.randint(1, V, (3, 4))
    lengths = torch.full((3,), 4, dtype=torch.long)
    out = adapter(enc_out, phrases, lengths)
    assert not torch.allclose(out, enc_out)
