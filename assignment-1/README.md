# Metadata Extraction from Rental Agreements

Extracts **Agreement Value, Start Date, End Date, Renewal Notice (Days), Party One and Party Two**
from rental agreements given as `.docx` files or scanned images (`.png`), regardless of template.
Everything runs **locally with open-source models**, with no API keys. **No regex or hand-written
patterns are used to locate values**: a language model reads the document and decides what each field is.

## Results

Per-field recall, as defined in the assignment: exact match of the extracted value against the
label, divided by the number of documents.

| Field | **LLM: test** | LLM: train (validation) | QA baseline: test | QA baseline: train |
|---|---|---|---|---|
| Agreement Value | **1.00** | 0.625 | 0.75 | 0.25 |
| Agreement Start Date | **1.00** | 0.625 | 0.50 | 0.125 |
| Agreement End Date | **0.75** | 0.375 | 0.50 | 0.375 |
| Renewal Notice (Days) | **1.00** | 0.375 | 1.00 | 0.375 |
| Party One | **0.75** (1.00 ignoring case) | 0.25 | 1.00 | 0.25 |
| Party Two | **0.50** | 0.25 | 0.00 | 0.00 |
| **Mean** | **0.833** (0.875 ignoring case) | 0.417 | 0.625 | 0.229 |

*Train = the 8 labelled training documents that are not used as few-shot examples. Full tables are
in `outputs/recall_*.csv`.*

### Test-set predictions (primary method, `outputs/predictions_test_llm.csv`)

| File Name | Value | Start | End | Notice (days) | Party One | Party Two |
|---|---|---|---|---|---|---|
| 24158401-Rental-Agreement | 12000 | 01.04.2008 | 31.03.2009 | 60 | Hanumaiah | Vishal Bhardwaj |
| 95980236-Rental-Agreement | 9000 | 01.04.2010 | 31.03.2011 | 30 | S.Sakunthala | V.V.Ravi ✗ (label: V.V.Ravi Kian) |
| 156155545-Rental-Agreement-Kns-Home | 12000 | 15.12.2012 | 14.12.2013 ✗ (label: 14.11.2013) | 30 | V.K.NATARAJ | VYSHNAVI DAIRY SPECIALITIES Private Ltd |
| 228094620-Rental-Agreement | 15000 | 07.07.2013 | 06.06.2014 | 30 | Kapil Mehrotra ✗ (label: KAPIL MEHROTRA, case only) | B.Kishore ✗ (label: .B.Kishore) |

## Approach

```
 .docx ──► python-docx (paragraphs + tables) ──┐
                                               ├─► plain text ─► model extraction ─► format normalisation ─► JSON
 .png  ──► 2x upscale ─► OCR ──────────────────┘
```

1. **Document → text** (`src/loaders.py`)
   - `.docx`: paragraph and table text via `python-docx`.
   - Images: OCR with Apple Vision on macOS (`ocrmac`); everywhere else, EasyOCR. Upscaling the image
     2x first was important: without it, Vision silently skipped short lines such as a party's name.

2. **Text → fields: primary method, a few-shot local LLM** (`src/extractors.py::LLMExtractor`)
   - Model: `Qwen/Qwen2.5-3B-Instruct`, a 3B instruction-tuned model, run with greedy decoding.
   - The prompt describes each field in plain language (e.g. "the monthly rent, not the deposit";
     "end = start + duration − 1 day if only a duration is given") and includes **two labelled training
     agreements as worked examples**: one `.docx` and one OCR'd scan. The model answers in JSON.
   - A second, narrow LLM call reduces each party description to just the name(s). For example,
     "Sri Vishal Bhardwaj S/O Charnel Singh" becomes "Vishal Bhardwaj". This is also few-shot, with
     synthetic examples only, so no test data appears in the prompt.
   - Why an LLM: the documents use many different templates and the answers are often implicit:
     "two months notice" means 60 days, "for 11 months from 1st April" gives the end date, and the
     owner may be called the lessor, the landlord or "the party of the first part". A generative
     model handles all of these without template-specific logic.

3. **Text → fields: baseline, extractive QA** (`src/extractors.py::QAExtractor`)
   - Model: `deepset/roberta-base-squad2`. Each field is asked as 2–3 paraphrased questions over
     sliding 384-token windows, and the highest-probability span wins.
   - It is good at spans that appear verbatim in the text (rent, notice period, Party One), but it
     cannot compute an end date or reliably tell the two parties apart.

4. **Format normalisation** (`src/normalize.py`). This step never searches the document. It only
   converts the model's answer to the label format: dates become `dd.mm.yyyy` (`dateparser`),
   amounts like "Rs.12,000/-" or "six thousand five hundred" become `12000` (`word2number`),
   durations become days, and leading honorifics are removed.

5. **Evaluation** (`src/evaluate.py`): per-field recall with a **strict** exact match (the
   assignment's metric) and a **lenient** variant that ignores case and whitespace.

### Choices and honest caveats
- **Validation.** Prompt wording was iterated mainly on the training documents. I also looked at
  test-set errors while iterating, so with only 4 test documents the test score is optimistic. The
  final prompt contains no test text.
- **Labels have noise that caps the achievable exact-match recall:**
  - `train.csv` rows `54770958` and `54945838` appear **swapped**: each image contains the other
    row's parties and rent. The model's predictions match the document content, so they score as
    misses.
  - Some labels are impossible calendar dates (`31.11.2009`, `31.02.2011`, `31.04.2011`).
  - Labels contain stray characters (`.B.Kishore`), are inconsistent about titles (`MR.K.Kuttan`
    keeps one, others drop it), and some values are not in the file at all. For example, the
    `…-Page-1` document has no notice clause but is labelled 15 days.
- **Leakage.** `24158401` is listed in both `train.csv` and `test.csv`, and its file is only in
  `test/`. It is never used as a few-shot example.
- **Limitations.**
  - A 3B model is a deliberate trade-off: it runs on a laptop at ~10–15 s per document. A 7B+ model,
    or a few hundred labelled documents for fine-tuning, would be the next step.
  - Heavily degraded scans (e.g. `54770958`) still produce OCR noise that the model cannot recover.
  - `44737744` is itself OCR'd text with garbled values, so its rent cannot be read correctly.

## Project structure

```
assignment-1/
├── data/                      # provided data (train/, test/, train.csv, test.csv)
├── src/
│   ├── loaders.py             # docx / OCR → text
│   ├── extractors.py          # LLMExtractor (primary), QAExtractor (baseline)
│   ├── normalize.py           # output formatting only
│   └── evaluate.py            # per-field recall
├── predict.py                 # CLI: predict + score a split
├── app.py                     # FastAPI REST service
├── notebooks/walkthrough.ipynb# executed end-to-end demo with results & error analysis
├── outputs/                   # predictions_*.csv and recall_*.csv
└── requirements.txt
```

## How to run

Requires Python 3.10+. The first run downloads about 6 GB for Qwen2.5-3B, 0.5 GB for RoBERTa, and
(off macOS) the EasyOCR weights. A GPU or Apple Silicon is used automatically when available.

```bash
cd assignment-1
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```bash
python predict.py --split test --method llm     # primary method → outputs/predictions_test_llm.csv
python predict.py --split train --method llm    # validation score
python predict.py --split test --method qa      # baseline
```

Each command prints the predictions and the per-field recall table and writes both to `outputs/`.

**Windows / Linux:**
- Activate the environment with `.venv\Scripts\activate` on Windows.
- Scanned images are OCR'd with EasyOCR instead of Apple Vision. With EasyOCR the LLM scores
  **0.792** mean test recall (one rent is read as 9200 instead of 9000) and 0.438 on train.
- Without a GPU, the 3B model runs in bfloat16 on CPU at roughly 4–5 minutes per document. The QA
  baseline takes a few seconds.
- To reproduce the OCR difference on a Mac: `OCR_ENGINE=easyocr python predict.py ...`.

## REST API

```bash
uvicorn app:app --port 8000
```

```bash
curl -F "file=@data/test/95980236-Rental-Agreement.png" "http://localhost:8000/extract?method=llm"
```

Response:

```json
{"file": "95980236-Rental-Agreement.png", "method": "llm",
 "fields": {"Aggrement Value": "9000", "Aggrement Start Date": "01.04.2010", "Aggrement End Date": "31.03.2011",
            "Renewal Notice (Days)": "30", "Party One": "S.Sakunthala", "Party Two": "V.V.Ravi"}}
```

- `POST /extract` accepts `.docx`, `.png`, `.jpg` or `.tif` as a multipart field named `file`.
  The optional `method` is `llm` (default) or `qa`.
- `GET /health` is a liveness check.
- Interactive docs are at `http://localhost:8000/docs`.
- Models load on the first request, which takes about a minute; later requests take about 10–15 s
  on an Apple M4.
