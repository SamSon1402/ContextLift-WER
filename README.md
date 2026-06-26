# ContextLift-WER

**Text-only contextual adaptation for European-language ASR.** Recover domain
jargon that generic speech engines mis-hear — using only a glossary of terms, no
audio data and no fine-tuning.

> Built as a demonstrator aimed at Reson8's *Machine Learning Engineer* role.
> It implements, end-to-end and runnable offline, the core mechanism Reson8
> sells: adapt a speech model to a domain *from text* in seconds.

---

## The problem

English ASR is largely solved; accuracy collapses the moment language gets
specific. A generic engine hears the right sounds but emits the wrong tokens,
usually by splitting one term into several:

| reference | generic engine |
|---|---|
| `électrocardiogramme` | `électro cardio gramme` |
| `l'amoxicilline` | `l amoxi siline` |
| `titrisation` | `titri sation` |

These are exactly the words that carry the meaning in a clinical, legal or
financial transcript — so a 3–4% headline WER hides a near-total failure on the
terms that matter.

## The approach

Adaptation is **decoupled from the acoustic model** and driven purely by a text
glossary, mirroring the "describe your domain in text, adapt in seconds"
contract. Two complementary paths share one `Glossary`:

```
                         ┌─────────────────────────────┐
   domain glossary  ───► │  Glossary  (phonetic index) │
   (text only)           └──────────────┬──────────────┘
                                         │
        ┌────────────────────────────────┼─────────────────────────────┐
        ▼                                                               ▼
  ContextualCorrector  (symbolic, runs anywhere)        ContextualAdapter (PyTorch)
  - phonetic + lexical span matching                    - BiLSTM context encoder
  - variable-width window, stopword guards              - multi-head attention bias
  - rewrites ASR hypotheses post-hoc                    - additive shallow fusion
        │                                                               │
        ▼                                                               ▼
  produces the runnable WER drop below            production path: biases encoder
                                                  states at inference time
```

* **`ContextualCorrector`** (symbolic) is the path that produces the measurable
  WER reduction in this repo. It slides a 1–3 word window over a hypothesis and,
  where a span *sounds like* a glossary term (French phonetic key) or is a near
  spelling of it, rewrites it to the canonical term. Stopword and margin guards
  keep precision high so clean speech is never touched.

* **`ContextualAdapter`** (`bias/adapter.py`, PyTorch) is the production-grade
  neural equivalent: an attention-based adapter that biases an acoustic encoder's
  hidden states toward context-phrase embeddings, following the contextual-adapter
  line of ASR research. It is framework-real (correct shapes, masking, gradients)
  and unit-tested; it is not trained inside this repo.

The acoustic model is hidden behind a one-method `ASRBackend` protocol, so the
same adaptation logic runs over a **deterministic offline replay** (for
reproducible benchmarking) or a **real faster-whisper** backend (for audio).

## Results

Offline benchmark over hand-built French eval sets (10 utterances per domain,
realistic generic-engine errors). Reproduce with `make bench`:

```
  domain            WER gen  WER adp   Δ abs   Δ rel
  --------------------------------------------------
  finance_fr         37.14%   10.00%  27.14   73.1%
  legal_fr           27.63%    7.89%  19.74   71.4%
  medical_fr         36.00%    5.33%  30.67   85.2%
  --------------------------------------------------
  mean               33.59%    7.74%  25.85   77.0%
```

Every run records its seed, git SHA, Python/platform and package versions into
`runs/<name>.json`, so any number above is traceable and re-runnable bit-for-bit.

> **On the numbers:** the eval sets here are small and authored to exercise the
> algorithm, so treat them as a demonstrator, not a published benchmark. The
> matching logic and metrics are real; the next step is wiring the
> `WhisperBackend` to a held-out audio set (Common Voice FR + a clinical term
> list) and reporting WER on that.

## Quickstart

```bash
pip install -e .                 # core, pure-Python (pyyaml only)

contextlift eval  --config configs/medical_fr.yaml --show-rows
contextlift bench                # leaderboard across all domains
contextlift adapt --config configs/finance_fr.yaml \
    --text "la titri sation des créances reste encadrée"
#   adapted: la titrisation des créances reste encadrée
```

Optional extras:

```bash
pip install -e ".[neural]"       # PyTorch adapter + its tests
pip install -e ".[whisper]"      # real audio transcription via faster-whisper
pip install -e ".[dev]" && pytest -q
```

## Layout

```
src/contextlift/
  text/normalize.py      French text normalization (explicit, configurable)
  metrics/wer.py         WER/CER via full Levenshtein alignment
  phonetics/fr.py        dependency-free French phonetic key
  bias/glossary.py       glossary → phonetic index, dual-channel matching
  bias/corrector.py      contextual biasing as hypothesis rewriting  ← core
  bias/adapter.py        PyTorch attention-based contextual adapter
  asr/base.py            ASRBackend protocol
  asr/whisper_backend.py ReplayBackend (offline) + WhisperBackend (audio)
  config.py              YAML experiment config (the reproducibility unit)
  eval.py                generic-vs-adapted evaluation harness
  reproducibility.py     seed pinning + environment capture
  cli.py                 eval / bench / adapt
configs/                 one YAML per domain
data/domains/*.glossary  text-only domain vocabularies
data/eval/*.jsonl        {id, reference, generic_hypothesis}
tests/                   wer, phonetics, corrector+pipeline, adapter
```

## Design notes / where this goes next

- **Why a phonetic key, not embeddings?** Most jargon errors are acoustic
  splits; a phonetic key recovers them with zero training and full determinism,
  which is the right default. `phonetic_key` is the single seam to swap in a
  trained G2P (e.g. via NeMo) when one is available.
- **Why decouple from the acoustic model?** It makes adaptation a text operation
  and keeps the benchmark reproducible without a GPU. The neural adapter is the
  same idea pushed into the encoder for cases the post-hoc rewrite can't reach
  (heavy overlap, novel acoustics).
- **Performance:** the matching hot loop is O(spans × glossary) and is the
  natural candidate for a Rust extension (pyo3) — the interface (`Glossary.best_match`)
  is already isolated for exactly that.

## References

- Contextual adapters / attention-based biasing for ASR (Le et al.; Sun et al.).
- On-the-fly text retrieval for end-to-end ASR adaptation.
- Shallow fusion and context biasing for RNN-T / CTC decoders.
