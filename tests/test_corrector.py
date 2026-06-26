from pathlib import Path

from contextlift.bias.corrector import ContextualCorrector
from contextlift.bias.glossary import Glossary
from contextlift.config import ExperimentConfig
from contextlift.eval import run_eval

ROOT = Path(__file__).resolve().parent.parent


def _corrector(terms):
    return ContextualCorrector(Glossary(terms))


def test_recovers_split_jargon():
    c = _corrector(["amoxicilline", "tachycardie"])
    out = c.correct("on prescrit de l amoxi siline")
    assert "amoxicilline" in out.text
    assert len(out.rewrites) == 1


def test_does_not_touch_clean_text():
    c = _corrector(["amoxicilline", "tachycardie", "posologie"])
    clean = "le patient va beaucoup mieux ce matin"
    out = c.correct(clean)
    assert out.text == clean
    assert out.rewrites == []


def test_does_not_swallow_leading_article():
    c = _corrector(["paracétamol"])
    out = c.correct("du para cétamol")
    # the article must survive
    assert out.text.split()[0] == "du"
    assert "paracétamol" in out.text


def test_eval_pipeline_reduces_wer():
    cfg = ExperimentConfig.load(ROOT / "configs" / "medical_fr.yaml")
    res = run_eval(cfg)
    assert res.wer_adapted < res.wer_generic
    assert res.abs_wer_reduction > 10.0
    assert res.jargon_recovered >= res.n_utts  # at least one recovery per utt


def test_eval_is_reproducible():
    cfg = ExperimentConfig.load(ROOT / "configs" / "legal_fr.yaml")
    a = run_eval(cfg)
    b = run_eval(cfg)
    assert a.wer_adapted == b.wer_adapted
    assert a.jargon_recovered == b.jargon_recovered
