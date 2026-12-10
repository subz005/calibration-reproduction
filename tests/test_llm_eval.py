import numpy as np
import pytest
import torch

from src import llm_eval


def row(labels="ABCD", answer="C", n=4):
    return {"id": "q1", "question": "Which?", "answerKey": answer,
            "choices": {"text": [f"option {i}" for i in range(n)], "label": list(labels)}}


def test_letter_and_number_labels_give_the_same_answer():
    assert llm_eval.parse_question(row("ABCD", "C"))["answer"] == 2
    assert llm_eval.parse_question(row("1234", "3"))["answer"] == 2


@pytest.mark.parametrize("bad", [row("ABC", "C", 3), row("ABCDE", "E", 5), row("ABCD", "X")])
def test_questions_that_do_not_fit_four_letters_are_dropped(bad):
    assert llm_eval.parse_question(bad) is None


def test_prompt_lists_options_under_letters_and_hides_the_answer():
    text = llm_eval.build_prompt(llm_eval.parse_question(row("1234", "3")))
    assert "A. option 0" in text and "D. option 3" in text and "1." not in text
    # Changing the right answer must not change the prompt.
    assert text == llm_eval.build_prompt(llm_eval.parse_question(row("1234", "1")))


@pytest.fixture(scope="module")
def tiny():
    return llm_eval.tiny_model()


def questions():
    texts = ["Short?", "A much longer question about rocks, rain and rivers?", "Why is the sky blue?"]
    return [{"id": str(i), "question": t, "options": ["w", "xx", "yyy", "zzzz"], "answer": i} for i, t in enumerate(texts)]


def test_batched_scores_equal_one_at_a_time(tiny):
    model, tok = tiny
    together, mass = llm_eval.score_questions(model, tok, questions(), batch_size=3)
    alone, mass_alone = llm_eval.score_questions(model, tok, questions(), batch_size=1)
    np.testing.assert_allclose(together, alone, atol=1e-4)
    np.testing.assert_allclose(mass, mass_alone, atol=1e-5)
    assert together.shape == (3, 4) and ((mass > 0) & (mass < 1)).all()


def test_scores_are_the_logits_after_the_full_prompt(tiny):
    model, tok = tiny
    q = questions()[0]
    ids = tok(llm_eval.chat_text(tok, q), add_special_tokens=False, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        last = model(input_ids=ids).logits[0, -1]
    got, _ = llm_eval.score_questions(model, tok, [q], batch_size=1)
    np.testing.assert_allclose(got[0], last[llm_eval.letter_ids(tok)].numpy(), atol=1e-5)


def test_a_tokenizer_that_splits_letters_is_an_error():
    class Splits:
        def encode(self, text, add_special_tokens):
            return [1, 2]

    with pytest.raises(ValueError, match="single token"):
        llm_eval.letter_ids(Splits())
