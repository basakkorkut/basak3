import argparse
from .nlp_user import parse_user_profile
from .ingest_pdf import extract_pregnancy_sentences
from .pregnancy_rules import categorize_sentence
from .decision_engine import decide

def main(pdf_path: str, user_text: str):
    user = parse_user_profile(user_text)
    if not user.get("status"):
        print("[Uyarı] Kullanıcı statüsü algılanamadı. Yine de devam ediyorum…")

    raw_hits = extract_pregnancy_sentences(pdf_path)
    if not raw_hits:
        print("[Bilgi] PDF’de hamilelik/laktasyonla ilgili cümle bulunamadı.")

    enriched = []
    for h in raw_hits:
        cats = categorize_sentence(h["text"])
        enriched.append({**h, **cats})

    result = decide(user, enriched)

    print("\n=== Kullanıcı Profili ===")
    print(user)

    print("\n=== Karar ===")
    print(result["decision"].upper())

    print("\n=== Dayanak Cümleler ===")
    if result["reasons"]:
        for r in result["reasons"]:
            print(f"(Sayfa {r['page']}) {r['label']} | T{r.get('trimester')}: {r['text']}")
    else:
        print("Dayanak cümle yok.")

    print("\n=== Not ===")
    print(result["disclaimer"])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True, help="Prospektüs PDF yolu")
    ap.add_argument("--input", required=True, help="Kullanıcı metni")
    args = ap.parse_args()
    main(args.pdf, args.input)
