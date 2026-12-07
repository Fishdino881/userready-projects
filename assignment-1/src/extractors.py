"""Model-based field extractors. Both expose `extract(text) -> dict` with the label field names.

* LLMExtractor  - a local instruction-tuned LLM (Qwen2.5-3B-Instruct) prompted with a field
                  schema and few-shot examples taken from the training set.
* QAExtractor   - an extractive question-answering transformer (RoBERTa fine-tuned on SQuAD 2.0)
                  asked several paraphrased questions per field; the most confident span wins.

Neither uses regular expressions or hand-written patterns to locate values: everything a field
contains comes from the model. `normalize.py` then only reformats it to the label format.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import torch

from .normalize import FIELDS, normalize_record

LLM_MODEL = "Qwen/Qwen2.5-3B-Instruct"
QA_MODEL = "deepset/roberta-base-squad2"


def _device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# --------------------------------------------------------------------------------------
# 1. Generative extractor (local LLM, few-shot)
# --------------------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an information-extraction assistant for rental / lease agreements.
Documents come in many different templates and some were produced by OCR, so expect typos.
Read the whole agreement and return ONLY a JSON object with exactly these keys:

"Aggrement Value": the monthly rent amount as a plain number (not the deposit or advance).
"Aggrement Start Date": the date the tenancy/lease period begins, formatted DD.MM.YYYY.
"Aggrement End Date": the date the tenancy/lease period ends, formatted DD.MM.YYYY. If only a
    duration is stated, work it out from the start date (end = start + duration - 1 day).
"Renewal Notice (Days)": the notice period (in days) either party must give to vacate,
    terminate or renew, as a number; one month = 30 days. Use "" if no notice period is stated.
"Party One": full name of the owner / lessor / landlord (the first party).
"Party Two": full name of the tenant / lessee (the second party).

For both parties: keep every initial and every part of the name (e.g. "L GOPINATH", not "GOPINATH");
if a party consists of several people, include all of them joined as in the document
(e.g. "A & B", "A and/or B"); for a company give the company name; drop titles such as
Mr., Mrs., Sri, Prof. and drop relations such as "S/o ...". Copy spelling exactly as written.
Do not add any explanation."""


NAME_CLEANUP_PROMPT = """You will be given the text describing one party of a contract.
Return only the party's own name(s), copied exactly (same spelling and capitalisation).
Remove titles (Mr., Mrs., Ms., Sri, Smt., Prof., Dr.), parent/spouse relations (S/o, D/o, W/o ...),
ages, addresses and nicknames. Keep every initial. Keep all co-parties and the word joining them.
Answer with the name only."""

NAME_CLEANUP_EXAMPLES = [
    ("Sri. R.K. SHARMA S/o Late M. Sharma, aged 50 years", "R.K. SHARMA"),
    ("Mr.T.Suresh , S/o. Mr. T. Gopal", "T.Suresh"),
    ("Mr. L RAJAN S/O K MURTHY", "L RAJAN"),
    ("A.K.Ravi Teja.,", "A.K.Ravi Teja"),
    ("Mrs.Anita Rao & Mr. Vikram Rao", "Anita Rao & Vikram Rao"),
    ("Mrs.Kolla Priya & Mr.Kolla Arun", "Kolla Priya & Kolla Arun"),
    ('Dr. Meena Iyer "Sai Krupa"', "Meena Iyer"),
    ("John D. Cruz and/or Maria L. Cruz", "John D. Cruz and/or Maria L. Cruz"),
    ("ACME TRADERS Pvt Ltd", "ACME TRADERS Pvt Ltd"),
]


@dataclass
class FewShotExample:
    text: str
    answer: dict


def _answer_json(answer: dict) -> str:
    def clean(v):
        if v is None or (isinstance(v, float) and v != v):
            return ""
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return str(v).strip()

    return json.dumps({k: clean(answer.get(k)) for k in FIELDS}, ensure_ascii=False)


def parse_json_object(generated: str) -> dict:
    start, end = generated.find("{"), generated.rfind("}")
    if start == -1 or end <= start:
        return {}
    try:
        data = json.loads(generated[start : end + 1])
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


@dataclass
class LLMExtractor:
    examples: list[FewShotExample] = field(default_factory=list)
    model_name: str = LLM_MODEL
    max_doc_chars: int = 12000
    name: str = "llm"

    def __post_init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = _device()
        # bfloat16 on CPU halves memory (~6 GB instead of ~12 GB for a 3B model).
        dtype = torch.float16 if self.device != "cpu" else torch.bfloat16
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=dtype).to(self.device)
        self.model.eval()

    def _messages(self, text: str) -> list[dict]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for ex in self.examples:
            messages.append({"role": "user", "content": f"AGREEMENT:\n{ex.text[: self.max_doc_chars]}"})
            messages.append({"role": "assistant", "content": _answer_json(ex.answer)})
        messages.append({"role": "user", "content": f"AGREEMENT:\n{text[: self.max_doc_chars]}"})
        return messages

    def extract_raw(self, text: str) -> dict:
        return parse_json_object(self._generate(self._messages(text), max_new_tokens=256))

    @torch.inference_mode()
    def _generate(self, messages: list[dict], max_new_tokens: int) -> str:
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        output = self.model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tokenizer.eos_token_id
        )
        return self.tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    def clean_party(self, party: str) -> str:
        """Second, narrow LLM pass: reduce a party description to just the name(s)."""
        if not str(party).strip():
            return ""
        messages = [{"role": "system", "content": NAME_CLEANUP_PROMPT}]
        for raw, clean in NAME_CLEANUP_EXAMPLES:
            messages += [{"role": "user", "content": raw}, {"role": "assistant", "content": clean}]
        messages.append({"role": "user", "content": str(party)})
        return self._generate(messages, max_new_tokens=48).splitlines()[0].strip().strip('"')

    def extract(self, text: str) -> dict:
        raw = self.extract_raw(text)
        for key in ("Party One", "Party Two"):
            raw[key] = self.clean_party(raw.get(key, ""))
        return normalize_record(raw)


# --------------------------------------------------------------------------------------
# 2. Extractive question-answering baseline
# --------------------------------------------------------------------------------------

QUESTIONS = {
    "Aggrement Value": [
        "What is the monthly rent?",
        "How much rent is payable every month?",
    ],
    "Aggrement Start Date": [
        "From which date does the lease start?",
        "When does the tenancy commence?",
        "On what date was the agreement made?",
    ],
    "Aggrement End Date": [
        "On which date does the lease end?",
        "Until what date is the agreement valid?",
    ],
    "Renewal Notice (Days)": [
        "How much notice must be given to vacate the premises?",
        "What is the notice period for termination?",
    ],
    "Party One": [
        "Between whom is the agreement made?",
        "What is the full name of the party of the first part?",
    ],
    "Party Two": [
        "What is the full name of the party of the second part?",
        "What is the name of the person who takes the premises on rent?",
    ],
}


@dataclass
class QAExtractor:
    model_name: str = QA_MODEL
    min_score: float = 0.01
    max_answer_tokens: int = 30
    name: str = "qa"

    def __post_init__(self):
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.device = _device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(self.model_name).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def answer(self, question: str, context: str) -> tuple[str, float]:
        """Best answer span over all 384-token windows of the context, with its probability."""
        enc = self.tokenizer(
            question,
            context,
            truncation="only_second",
            max_length=384,
            stride=128,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
            return_tensors="pt",
        )
        offsets = enc.pop("offset_mapping")
        enc.pop("overflow_to_sample_mapping", None)
        out = self.model(**{k: v.to(self.device) for k, v in enc.items()})
        start_probs = out.start_logits.softmax(-1).cpu()
        end_probs = out.end_logits.softmax(-1).cpu()

        best_text, best_score = "", 0.0
        for window in range(start_probs.shape[0]):
            is_context = torch.tensor([sid == 1 for sid in enc.sequence_ids(window)])
            s_probs = start_probs[window] * is_context
            e_probs = end_probs[window] * is_context
            # score(i, j) = P(start=i) * P(end=j) for i <= j < i + max_answer_tokens
            scores = torch.triu(s_probs[:, None] * e_probs[None, :])
            scores = torch.tril(scores, diagonal=self.max_answer_tokens - 1)
            flat = int(scores.argmax())
            i, j = divmod(flat, scores.shape[1])
            score = float(scores[i, j])
            if score > best_score:
                char_start, char_end = int(offsets[window, i, 0]), int(offsets[window, j, 1])
                best_text, best_score = context[char_start:char_end], score
        return best_text.strip(), best_score

    def extract_raw(self, text: str) -> dict:
        raw = {}
        for field_name, questions in QUESTIONS.items():
            answer, score = max((self.answer(q, text) for q in questions), key=lambda a: a[1])
            raw[field_name] = answer if score >= self.min_score else ""
        return raw

    def extract(self, text: str) -> dict:
        return normalize_record(self.extract_raw(text))
