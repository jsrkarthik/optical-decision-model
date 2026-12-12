import pytest

from odm.render import (ANSWER_PREFIX, Sample, TokenizerCheckError, code_token_ids, render,
                        render_prompt)


def make(**kw):
    base = dict(id="s1", task="T2_qot", group_id="lp1", state_text="osnr: 18 dB",
                question="Is the lightpath feasible?", options=("feasible", "infeasible"), answer_idx=0)
    base.update(kw)
    return Sample(**base)


def test_prompt_layout_ends_with_prefix():
    p = render_prompt(make())
    assert p.endswith(ANSWER_PREFIX)
    assert "A. feasible\nB. infeasible" in p


def test_render_fields():
    r = render(make())
    assert r["options"] == ["A", "B"] and r["answer_idx"] == 0 and r["group_id"] == "lp1"


def test_json_roundtrip():
    s = make(meta={"k": 1})
    assert Sample.from_json(s.to_json()) == s


@pytest.mark.parametrize("kw", [{"options": ("x",)}, {"answer_idx": 2}, {"group_id": ""}])
def test_invalid_samples(kw):
    with pytest.raises(ValueError):
        make(**kw)


def word_tokenizer(vocab):
    """Toy tokenizer: splits into words, keeps leading space on non-first words."""
    def encode(text):
        toks, cur = [], ""
        for ch in text:
            if ch == " " and cur:
                toks.append(cur); cur = " "
            else:
                cur += ch
        toks.append(cur)
        return [vocab.setdefault(t, len(vocab)) for t in toks]
    return encode


def test_single_token_codes_pass():
    assert len(code_token_ids(word_tokenizer({}))) == 2


def test_multi_token_code_fails():
    enc = word_tokenizer({})
    with pytest.raises(TokenizerCheckError):
        code_token_ids(enc, codes=("A", "B C"))


def test_char_tokenizer_fails():
    # " A" is two tokens (space + letter)
    with pytest.raises(TokenizerCheckError):
        code_token_ids(lambda s: [ord(c) for c in s])
