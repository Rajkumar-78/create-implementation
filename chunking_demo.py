import argparse, re
from pathlib import Path
import tiktoken
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

ENCODING = "cl100k_base"

def extract_pdf_text(pdf_path):
    reader = PdfReader(str(pdf_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages), pages

def fixed_chunks(text, size, overlap):
    """Return token-window chunks with token offsets."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("size must be positive and 0 <= overlap < size")
    enc = tiktoken.get_encoding(ENCODING)
    ids = enc.encode(text)
    step = size - overlap
    chunks = []
    for start in range(0, len(ids), step):
        end = min(start + size, len(ids))
        chunks.append({"text": enc.decode(ids[start:end]), "start_token": start,
                       "end_token": end, "token_count": end-start})
        if end == len(ids): break
    return chunks

def sentence_chunks(text, max_tokens):
    """Group complete sentences; a single overlong sentence is kept intact."""
    enc = tiktoken.get_encoding(ENCODING)
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    result, current, count = [], [], 0
    for sentence in sentences:
        if not sentence: continue
        n = len(enc.encode(sentence))
        if current and count + n > max_tokens:
            result.append({"text": " ".join(current), "token_count": count})
            current, count = [], 0
        current.append(sentence); count += n
    if current: result.append({"text": " ".join(current), "token_count": count})
    return result

def recursive_chunks(text, size=512, overlap=50):
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=ENCODING, chunk_size=size, chunk_overlap=overlap,
        separators=["\n\n", "\n", " ", ""])
    return splitter.split_text(text)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="sample_10_page_document.pdf")
    args = ap.parse_args()
    text, pages = extract_pdf_text(Path(args.pdf))
    enc = tiktoken.get_encoding(ENCODING)
    c256, c512 = fixed_chunks(text, 256, 32), fixed_chunks(text, 512, 50)
    sent, rec = sentence_chunks(text, 512), recursive_chunks(text, 512, 50)
    print(f"PDF pages: {len(pages)}")
    print(f"Total tokens ({ENCODING}): {len(enc.encode(text))}")
    print(f"Fixed 256/32: {len(c256)} chunks")
    print(f"Fixed 512/50: {len(c512)} chunks")
    print(f"Sentence chunks (max 512 tokens): {len(sent)} chunks")
    print(f"Recursive 512/50: {len(rec)} chunks")
    example = ("This sentence is deliberately long and contains enough words to cross "
               "a fixed token boundary, demonstrating how fixed chunking can split it. " * 40)
    demo = fixed_chunks(example, 40, 0)
    print("\nFixed-size boundary example:")
    print("Chunk 1 ending:", repr(demo[0]["text"][-100:]))
    print("Chunk 2 beginning:", repr(demo[1]["text"][:100]))
    print("\nFirst recursive chunk preview:")
    print(rec[0][:300] if rec else "(no chunks)")

if __name__ == "__main__": main()
