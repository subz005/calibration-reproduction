"""Extension, not part of the paper: answer-letter logits from a small LLM on ARC-Challenge.

    python -m src.llm_eval             # Qwen2.5-1.5B-Instruct, needs a GPU with about 8 GB
    python -m src.llm_eval --smoke     # tiny random model and made-up questions

Saves one 4-way logit vector per question. Experiment 6 does the calibration.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

LETTERS = "ABCD"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
INSTRUCTION = "Answer the multiple-choice question. Reply with only the letter of the correct option."


def parse_question(row):
    """ARC labels options A-D or 1-4. Keep four-option questions and store the answer by position."""
    labels, texts = list(row["choices"]["label"]), list(row["choices"]["text"])
    if len(texts) != 4 or row["answerKey"] not in labels:
        return None
    return {"id": row["id"], "question": row["question"], "options": texts, "answer": labels.index(row["answerKey"])}


def load_arc():
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet", repo_type="dataset")
    rows = pd.read_parquet(path).to_dict("records")
    kept = [q for q in map(parse_question, rows) if q]
    print(f"ARC-Challenge test: kept {len(kept)} of {len(rows)} questions (four options each)")
    return kept


def build_prompt(q):
    options = "\n".join(f"{letter}. {text}" for letter, text in zip(LETTERS, q["options"]))
    return f"{INSTRUCTION}\n\nQuestion: {q['question']}\n{options}"


def chat_text(tok, q):
    """The prompt up to the point where the model would write its answer."""
    return tok.apply_chat_template([{"role": "user", "content": build_prompt(q)}], tokenize=False,
                                   add_generation_prompt=True)


def letter_ids(tok):
    ids = [tok.encode(letter, add_special_tokens=False) for letter in LETTERS]
    if any(len(i) != 1 for i in ids):
        raise ValueError(f"each answer letter must be a single token, got {ids}")
    return [i[0] for i in ids]


@torch.no_grad()
def score_questions(model, tok, questions, batch_size=8):
    """Return (N, 4) letter logits and the share of next-token probability on those letters."""
    letters = letter_ids(tok)
    tok.padding_side = "right"  # then the answer position is the last real token of each row
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    logits, mass = [], []
    for i in range(0, len(questions), batch_size):
        texts = [chat_text(tok, q) for q in questions[i : i + batch_size]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
        last = enc["attention_mask"].sum(1) - 1
        z = out[torch.arange(len(texts), device=out.device), last].float()
        logits.append(z[:, letters].cpu())
        mass.append(z.softmax(1)[:, letters].sum(1).cpu())
    logits, mass = torch.cat(logits).numpy(), torch.cat(mass).numpy()
    if not np.isfinite(logits).all():
        raise RuntimeError("the model returned NaN or infinite logits")
    return logits, mass


def tiny_model():
    """A random two-layer Qwen2 with a character tokenizer. Downloads nothing."""
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    vocab = {c: i for i, c in enumerate(["<unk>", "<pad>", "\n", *map(chr, range(32, 127))])}
    core = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")
    tok = PreTrainedTokenizerFast(tokenizer_object=core, unk_token="<unk>", pad_token="<pad>")
    tok.chat_template = "{% for m in messages %}user: {{ m['content'] }}\n{% endfor %}answer: "
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=1024)
    return Qwen2ForCausalLM(config).eval(), tok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--smoke", action="store_true", help="tiny random model into results_smoke/")
    a = p.parse_args()
    if a.smoke:
        rng = np.random.default_rng(0)
        questions = [{"id": str(i), "question": f"What is {i} plus {i}?", "options": [str(i + d) for d in range(4)],
                      "answer": int(rng.integers(4))} for i in range(60)]
        (model, tok), name = tiny_model(), "tiny-random-model"
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        questions, name = load_arc(), a.model
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name).eval()
        if torch.cuda.is_available():
            model = model.to("cuda", torch.float16)
    logits, mass = score_questions(model, tok, questions, a.batch_size)
    labels = np.array([q["answer"] for q in questions])
    path = Path("results_smoke" if a.smoke else "results") / "logits" / "llm_arc.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, logits=logits, labels=labels, letter_mass=mass, ids=[q["id"] for q in questions],
                        model=name, synthetic=a.smoke)
    print(f"{name}: accuracy {(logits.argmax(1) == labels).mean():.3f} on {len(labels)} questions, wrote {path}")


if __name__ == "__main__":
    main()
