from dsmhqa.scoring import exact_match, normalize, token_f1

def test_normalize():
    assert normalize("The Kansas Song!") == "kansas song"


def test_exact_match():
    assert exact_match("the  Kansas Song", "Kansas Song.") == 1
    assert exact_match("Kansas", "Kansas Song") == 0


def test_token_f1():
    assert token_f1("Kansas Song", "Kansas Song") == 1.0
    assert token_f1("Missouri", "Kansas") == 0.0
    assert 0.0 < token_f1("Kansas Song", "the Kansas Song") <= 1.0
