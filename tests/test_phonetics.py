from contextlift.bias.glossary import Glossary
from contextlift.phonetics.fr import phonetic_key, phrase_key


def test_split_term_collapses_to_same_key():
    # a term split across tokens must share the multi-word phrase key
    assert phrase_key("electro cardio gramme") == phonetic_key("electrocardiogramme")


def test_homophone_keys_match():
    assert phonetic_key("ph") == phonetic_key("f")  # 'ph' -> /f/
    assert phonetic_key("quand") == phonetic_key("kan")


def test_distinct_words_differ():
    assert phonetic_key("chat") != phonetic_key("chien")


def test_glossary_best_match_recovers_term():
    g = Glossary(["amoxicilline", "tachycardie", "posologie"])
    m = g.best_match("amoxi siline")
    assert m is not None and m.term == "amoxicilline"
    assert m.score >= 0.75


def test_glossary_does_not_force_unrelated_match():
    g = Glossary(["amoxicilline"])
    m = g.best_match("bonjour")
    assert m is None or m.score < 0.6
