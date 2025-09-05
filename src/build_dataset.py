import os, csv, glob, math
from typing import Dict, List, Tuple

from .ingest_pdf import extract_pregnancy_sentences
from .pregnancy_rules import categorize_sentence
from .ml_model import predict_label  # varsa ML tahmini için (opsiyonel)

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "prospektus")
OUT_CSV  = os.path.join(os.path.dirname(__file__), "..", "data", "train_sentences.csv")

# Cümleleri filtrelemek için anahtarlar (hamilelik odak)
KEYWORDS = ("gebelik", "hamile", "trimester", "laktasyon", "emzirme", "pregnancy")

def _contains_keyword(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in KEYWORDS)

def scan_pdf(pdf_path: str) -> List[Dict]:
    """
    1) PDF'ten hamilelik/laktasyonla ilişkili cümleleri çıkar
    2) Kural (regex) + ML ile etiket öner
    3) CSV satırı formatına getir
    """
    rows: List[Dict] = []
    hits = extract_pregnancy_sentences(pdf_path)  # [{page, text}]
    for h in hits:
        text = (h["text"] or "").strip()
        if not text or not _contains_keyword(text):
            continue

        # Kural tabanlı + hibrit etiket
        cats = categorize_sentence(text)  # {"label","trimester","for_trying","strength",...}
        rule_label = cats.get("label") or "no_info"

        # Opsiyonel: eğitimli modelin tahmini (varsa)
        ml_label = predict_label(text)  # None olabilir

        # Basit uzlaşım: ML daha “güçlü” ise onu seç
        prio = {"contraindicated":3,"avoid":2,"caution":1,"no_info":0}
        final_label = rule_label
        label_source = "rule"
        if ml_label and prio.get(ml_label,0) > prio.get(rule_label,0):
            final_label = ml_label
            label_source = "ml"

        # Güven: kaba bir gösterge (rule güçlü +/− ml desteği)
        strength = int(cats.get("strength", 0))
        conf = 0.50 + 0.10*strength
        if label_source == "ml":
            conf += 0.15
        conf = max(0.0, min(0.99, conf))

        rows.append({
            "text": text,
            "label": final_label,
            "source_file": os.path.basename(pdf_path),
            "page": h.get("page", ""),
            "label_source": label_source,
            "conf": f"{conf:.2f}",
        })
    return rows

def main():
    pdfs = sorted(glob.glob(os.path.join(DATA_DIR, "*.pdf")))
    if not pdfs:
        print("[Uyarı] PDF bulunamadı ->", DATA_DIR)
        return

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    total_rows = 0

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["text","label","source_file","page","label_source","conf"])
        for i, pdf in enumerate(pdfs, 1):
            try:
                rows = scan_pdf(pdf)
                for r in rows:
                    wr.writerow([r["text"], r["label"], r["source_file"], r["page"], r["label_source"], r["conf"]])
                total_rows += len(rows)
                print(f"[{i}/{len(pdfs)}] {os.path.basename(pdf)} -> {len(rows)} satır")
            except Exception as e:
                print(f"[Hata] {pdf}: {e}")

    print(f"[OK] Toplam {len(pdfs)} PDF'ten {total_rows} satır yazıldı -> {OUT_CSV}")

if __name__ == "__main__":
    main()
