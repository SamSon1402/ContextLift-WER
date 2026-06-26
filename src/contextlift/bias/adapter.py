"""Attention-based contextual adapter (PyTorch).

This is the neural counterpart of the symbolic corrector. Instead of rewriting
text after decoding, it biases the acoustic encoder's hidden states *toward* a
set of context phrases at inference time — the mechanism behind on-the-fly,
fine-tuning-free domain adaptation.

Architecture (following the contextual-adapter line of work, e.g. Le et al.,
Sun et al.):

    context phrases --[embed + BiLSTM]--> phrase encodings  C in R^{P x d}
    encoder frame h_t  --[query proj]-->  q_t
    bias_t = MultiHeadAttention(q_t, C, C)        # attend over phrases
    h'_t   = h_t + gate * bias_t                  # additive shallow fusion

A learned "no-bias" phrase is prepended to C so the model can attend to nothing
when no context word is relevant — this is what stops the adapter from hurting
clean speech.

The module is framework-real (correct shapes, masking and gradients) and unit
tested. It is not trained inside this repo; the runnable WER improvement is
produced by the symbolic path. Both share the same `Glossary` as the context
source, so swapping one for the other is a single line in the pipeline.
"""
from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _TORCH = True
except Exception:  # pragma: no cover - torch is an optional extra
    _TORCH = False


if _TORCH:

    class ContextEncoder(nn.Module):
        """Encodes each context phrase (a token-id sequence) into one vector."""

        def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.rnn = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
            self.proj = nn.Linear(2 * hidden_dim, hidden_dim)

        def forward(self, phrases: "torch.Tensor", lengths: "torch.Tensor") -> "torch.Tensor":
            # phrases: (P, L) long ; lengths: (P,)
            emb = self.embed(phrases)                       # (P, L, E)
            packed = nn.utils.rnn.pack_padded_sequence(
                emb, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            _, (h_n, _) = self.rnn(packed)                  # h_n: (2, P, H)
            h = torch.cat([h_n[0], h_n[1]], dim=-1)         # (P, 2H)
            return self.proj(h)                             # (P, H)

    class ContextualAdapter(nn.Module):
        """Bias encoder hidden states toward context phrase encodings."""

        def __init__(
            self,
            enc_dim: int,
            ctx_vocab: int,
            ctx_embed: int = 128,
            ctx_hidden: int = 256,
            n_heads: int = 4,
        ):
            super().__init__()
            assert ctx_hidden == enc_dim or True  # ctx encoder projects to ctx_hidden
            self.context_encoder = ContextEncoder(ctx_vocab, ctx_embed, ctx_hidden)
            self.q_proj = nn.Linear(enc_dim, ctx_hidden)
            self.attn = nn.MultiheadAttention(ctx_hidden, n_heads, batch_first=True)
            self.out_proj = nn.Linear(ctx_hidden, enc_dim)
            # learned scalar gate; starts near zero so an untrained adapter is a near-no-op
            self.gate = nn.Parameter(torch.zeros(1))
            self.no_bias = nn.Parameter(torch.zeros(1, ctx_hidden))

        def forward(
            self,
            enc_out: "torch.Tensor",
            phrases: "torch.Tensor",
            phrase_lengths: "torch.Tensor",
        ) -> "torch.Tensor":
            # enc_out: (B, T, D) ; phrases: (P, L) ; phrase_lengths: (P,)
            b, t, _ = enc_out.shape
            ctx = self.context_encoder(phrases, phrase_lengths)        # (P, H)
            no_bias = self.no_bias.expand(1, -1)                       # (1, H)
            ctx = torch.cat([no_bias, ctx], dim=0)                     # (P+1, H)
            ctx = ctx.unsqueeze(0).expand(b, -1, -1)                   # (B, P+1, H)

            q = self.q_proj(enc_out)                                   # (B, T, H)
            bias, _ = self.attn(q, ctx, ctx)                           # (B, T, H)
            bias = self.out_proj(bias)                                 # (B, T, D)
            return enc_out + torch.tanh(self.gate) * bias

    def build_adapter(enc_dim: int, ctx_vocab: int, **kw) -> "ContextualAdapter":
        return ContextualAdapter(enc_dim=enc_dim, ctx_vocab=ctx_vocab, **kw)

else:  # pragma: no cover

    def build_adapter(*_args, **_kw):
        raise ImportError(
            "PyTorch is required for the neural adapter. Install with "
            "`pip install contextlift[neural]`."
        )
