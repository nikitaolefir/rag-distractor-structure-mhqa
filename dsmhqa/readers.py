import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = """Answer the question using only the passages below. Give the answer only.

Passages:
{passages}

Question: {question}
Answer:"""


def build_prompt(question, passages):
    body = "\n".join(f"[{i + 1}] ({t}) {x}" for i, (t, x) in enumerate(passages))
    return PROMPT.format(passages=body, question=question)


class LocalReader:
    def __init__(self, name, model_id, max_new_tokens=64):
        self.name = name
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto").to(self.device)
        self.model.eval()

    def answer(self, question, passages):
        prompt = build_prompt(question, passages)
        if self.tok.chat_template:
            ids = self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True, return_tensors="pt", return_dict=False).to(self.device)
        else:
            ids = self.tok(prompt, return_tensors="pt").input_ids.to(self.device)
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=self.max_new_tokens,
                                      do_sample=False, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][ids.shape[-1]:], skip_special_tokens=True).strip()

    def answer_ppl(self, question, passages):
        prompt = build_prompt(question, passages)
        if self.tok.chat_template:
            ids = self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True, return_tensors="pt", return_dict=False).to(self.device)
        else:
            ids = self.tok(prompt, return_tensors="pt").input_ids.to(self.device)
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id,
                                      output_scores=True, return_dict_in_generate=True)
        seq = out.sequences[0][ids.shape[-1]:]
        text = self.tok.decode(seq, skip_special_tokens=True).strip()
        nlls = [-torch.log_softmax(s[0], dim=-1)[t].item() for t, s in zip(seq, out.scores)]
        ppl = math.exp(sum(nlls) / len(nlls)) if nlls else float("nan")
        return text, ppl
