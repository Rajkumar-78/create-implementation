# Week 6 Day 3 — Task 1: Chunking Implementations

## Included
- `sample_10_page_document.pdf`: sample 10-page PDF
- `chunking_demo.py`: extraction, fixed token chunks, sentence chunks, recursive splitter
- `requirements.txt`

## Windows PowerShell setup
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python chunking_demo.py
```
Use your own PDF with `python chunking_demo.py --pdf "your_10_page_pdf.pdf"`.

## What is implemented
- `fixed_chunks(text, size, overlap)` uses `tiktoken` token IDs and returns offsets.
- `sentence_chunks(text, max_tokens)` groups whole sentences; an overlong sentence is preserved whole.
- `RecursiveCharacterTextSplitter` uses chunk size 512 and overlap 50.
- The terminal output includes a fixed-window boundary example showing a sentence split.

## Count note
Chunk counts depend on the source PDF. The example counts 74, 38, and 36 are not universal. With conventional token-window formulas, 74 at 256/32 and 38 at 512/50 imply incompatible source lengths, so this script calculates and prints actual counts rather than hardcoding them.

Submit the script, source PDF, and a screenshot of your actual terminal output.
