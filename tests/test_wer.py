from contextlift.metrics.wer import cer, wer, word_errors


def test_perfect_match():
    assert wer("le patient va bien", "le patient va bien") == 0.0


def test_single_substitution():
    # 1 sub over 4 ref words
    assert wer("le patient va bien", "le patient va mal") == 0.25


def test_deletion_and_insertion():
    res = word_errors("a b c d", "a c d e").counts
    assert res.deletions == 1   # 'b' missing
    assert res.insertions == 1  # 'e' added
    assert res.ref_len == 4


def test_normalization_ignores_case_and_punct():
    assert wer("Dyspnée, tachycardie.", "dyspnee tachycardie") == 0.0


def test_cer_basic():
    assert cer("chat", "chat") == 0.0
    assert 0.0 < cer("chat", "chats") <= 0.25
