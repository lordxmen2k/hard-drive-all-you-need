"""Tests for the Lexicon.  Assert what must hold; refuse what must not pass."""
import hashlib, os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lexicon.model import Lexicon, build, bond_of
from lexicon import bond as B
from lexicon.store import read_entries, btree_get, tree_depth

TEXT = """Norway is a country in the north of Europe. Oslo is the capital city of Norway.
Sweden is a country in the north of Europe. Stockholm is the capital city of Sweden.
Denmark is a country in the north of Europe. Copenhagen is the capital city of Denmark.
France is a country in the west of Europe. Paris is the capital city of France.
Japan is a country in the east of Asia. Tokyo is the capital city of Japan.
Kenya is a country in the east of Africa. Nairobi is the capital city of Kenya.
Chile is a country in the south of America. Santiago is the capital city of Chile.
Canada is a country in the north of America. Ottawa is the capital city of Canada.
The capital of Zambia is Lusaka. Lusaka is the capital city of Zambia. Lusaka is a large city.
The capital of Ghana is Accra. Accra is the capital city of Ghana. Accra is a large city.
The capital of Cuba is Havana. Havana is the capital city of Cuba. Havana is a large city.
Oslo is a city in Norway. Stockholm is a city in Sweden. Paris is a city in France.
Tokyo is a city in Japan. Nairobi is a city in Kenya. Santiago is a city in Chile.
Ottawa is a city in Canada. Lusaka is a city in Zambia. Accra is a city in Ghana.
Havana is a city in Cuba. Bergen is a city in Norway. Gothenburg is a city in Sweden.
The krone is the currency of Norway. The krona is the currency of Sweden.
The krone is the currency of Denmark. The franc is the currency of France.
"""


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d = tmp_path_factory.mktemp("lex")
    corpus = d / "tiny.txt"
    corpus.write_text(TEXT * 6, encoding="utf-8")
    out = d / "tiny.lex"
    build(str(corpus), str(out), vocab=500, mode="sentence", orders=(1, 2, 3), cap=32, log=lambda *a: None)
    return str(out)


def test_bond_is_nested():
    marks = np.random.default_rng(1).integers(0, 2 ** 62, size=10, dtype=np.uint64)
    ids = [3, 7, 9, 2]
    b4 = bond_of(ids, marks)
    b3 = bond_of(ids[1:], marks)
    assert int(B.suffix_bond(np.uint64(b4), np.uint64(marks[ids[0]]), 4, 4)) == b3
    assert bond_of([], marks) == int(B.salt(0))


def test_trie_round_trip(model):
    m = Lexicon.load(model)
    for i in range(1, m.V + 1):
        w = m.word(i)
        assert m.word_id(w) == i
    assert m.word_id("zzzznotaword") == 0


def test_btree_matches_entries(model):
    m = Lexicon.load(model)
    ent = read_entries(m.pager, m.h["bond_root"])
    assert len(ent) > 0
    for r in ent[:: max(1, len(ent) // 40)]:
        e = btree_get(m.pager, m.h["bond_root"], int(r["key"]))
        assert e is not None
        assert tuple(int(x) for x in e) == tuple(int(r[c]) for c in "abcdefghijklm")
    assert tree_depth(m.pager, m.h["bond_root"]) >= 1


def test_ladder_is_a_distribution(model):
    m = Lexicon.load(model)
    ctx = [m.word_id(w) for w in "the capital of norway".split()]
    r = m.ladder(ctx)
    assert abs(float(r["p"].sum()) - 1.0) < 1e-6
    assert r["reads"] > 0 and r["rungs"] >= 1
    assert 0 < r["share"] <= 1.0


def test_ask_answers_from_the_text(model):
    m = Lexicon.load(model)
    for q, a in [("What is the capital of Norway?", "oslo"), ("What is the capital of France?", "paris"),
                 ("What is the capital of Zambia?", "lusaka"), ("What is the capital of Cuba?", "havana")]:
        r = m.ask(q)
        assert r["word"] is not None, q
        assert m.word(r["word"]) == a, (q, m.word(r["word"]))
        assert r["share"] >= 0.5
        assert r["reads"] < 5000


def test_ask_abstains_without_evidence(model):
    m = Lexicon.load(model)
    assert m.ask("What is the capital of Atlantis?")["word"] is None
    assert m.ask("")["word"] is None
    assert m.ask("???")["word"] is None


def test_ask_ignores_word_order(model):
    m = Lexicon.load(model)
    base = m.ask("What is the capital of Norway?")
    assert m.word(base["word"]) == "oslo"
    for q in ["capital Norway of the what is", "Norway the capital of is what",
              "the of capital what Norway is", "Norway what is the capital of"]:
        r = m.ask(q)
        assert r["word"] == base["word"], (q, m.word(r["word"]) if r["word"] else None)
        assert r["hole"] == base["hole"] and r["hits"] == base["hits"]


def test_ask_answers_another_relation(model):
    m = Lexicon.load(model)
    for q, a in [("What is the currency of Norway?", "krone"),
                 ("What is the currency of Sweden?", "krona"),
                 ("currency Norway of what the is", "krone"),
                 ("The currency of France is?", "franc")]:
        r = m.ask(q)
        assert r["word"] is not None, q
        assert m.word(r["word"]) == a, (q, m.word(r["word"]))


def test_ask_abstains_on_a_relation_the_text_never_states(model):
    m = Lexicon.load(model)
    assert m.ask("What is the population of Norway?")["word"] is None
    assert m.ask("What is the official language of Norway?")["word"] is None


def test_ask_refuses_low_confidence(model):
    m = Lexicon.load(model)
    r = m.ask("What is the capital of Norway?", tau=1.01)
    assert r["word"] is None
    assert r["share"] > 0


def test_model_file_is_deterministic(tmp_path):
    corpus = tmp_path / "c.txt"
    corpus.write_text(TEXT, encoding="utf-8")
    a, b = tmp_path / "a.lex", tmp_path / "b.lex"
    build(str(corpus), str(a), vocab=300, mode="sentence", orders=(1, 2), cap=16, log=lambda *x: None)
    build(str(corpus), str(b), vocab=300, mode="sentence", orders=(1, 2), cap=16, log=lambda *x: None)
    ha = hashlib.sha256(a.read_bytes()).hexdigest()
    hb = hashlib.sha256(b.read_bytes()).hexdigest()
    assert ha == hb


def test_refuses_bad_input(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        build(str(empty), str(tmp_path / "e.lex"), log=lambda *x: None)
    junk = tmp_path / "junk.lex"
    junk.write_bytes(b"not a model" * 1000)
    with pytest.raises(ValueError):
        Lexicon.load(str(junk))
    with pytest.raises(FileNotFoundError):
        Lexicon.load(str(tmp_path / "missing.lex"))


def test_the_loss_is_fitted_and_written_to_the_model(tmp_path):
    corpus = tmp_path / "tiny.txt"
    corpus.write_text(TEXT * 6, encoding="utf-8")
    out = tmp_path / "fit.lex"
    h = build(str(corpus), str(out), vocab=500, mode="stream", orders=(1, 2, 3), cap=32,
              dev_frac=0.3, loss_iters=15, log=lambda *a: None)
    assert "alpha" in h and abs(sum(h["alpha"]) - 1.0) < 1e-9
    assert min(h["alpha"]) >= 0.0
    assert h["loss"]["dev_tokens"] > 0
    assert h["loss"]["ppl"] <= h["loss"]["ppl0"] + 1e-9        # a loss that goes down
    m = Lexicon.load(str(out))
    assert m.h["alpha"] == h["alpha"]
    assert "alpha" not in build(str(corpus), str(tmp_path / "plain.lex"), vocab=500, mode="stream",
                                orders=(1, 2, 3), cap=32, log=lambda *a: None)
    ctx = [m.word_id(w) for w in "the capital of norway".split()]
    r = m.ladder(ctx)
    assert abs(float(r["p"].sum()) - 1.0) < 1e-6


def test_model_without_bonds_is_a_backing_distribution(tmp_path):
    corpus = tmp_path / "c.txt"
    corpus.write_text(TEXT, encoding="utf-8")
    out = tmp_path / "nb.lex"
    build(str(corpus), str(out), vocab=300, mode="sentence", orders=(1,), bonds=False, cap=16, log=lambda *x: None)
    m = Lexicon.load(str(out))
    assert m.h["K"] == 0
    r = m.ladder([m.word_id("oslo")])
    assert abs(float(r["p"].sum()) - 1.0) < 1e-6
    assert r["rungs"] == 0
