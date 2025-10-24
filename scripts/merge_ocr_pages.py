import os
import glob
from collections import defaultdict

def load_and_merge_ocr(ocr_dir: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    pdf_paragraphs = defaultdict(list)
    all_txts = glob.glob(os.path.join(ocr_dir, "*.jpg.txt"))

    for txt_path in all_txts:
        filename = os.path.basename(txt_path)
        if "_" not in filename:
            continue
        pdf_name, page_part = filename.split("_", 1)
        page_num = int(page_part.split(".")[0])

        with open(txt_path, encoding='utf-8') as f:
            text = f.read().strip()
            if text:
                pdf_paragraphs[pdf_name].append((page_num, text))

    print(f"Detected {len(pdf_paragraphs)} papers")

    for pdf, paragraphs in pdf_paragraphs.items():
        paragraphs.sort()
        merged = "\n\n".join([p[1] for p in paragraphs])

        out_path = os.path.join(output_dir, f"{pdf}.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(merged)

        print(f"writed into {pdf}.txt ({len(paragraphs)}，merge completed)")

if __name__ == "__main__":
    ocr_input_dir = "data/ocr_rl"
    output_dir = "data/ocr_rl_merge"

    load_and_merge_ocr(ocr_input_dir, output_dir)
