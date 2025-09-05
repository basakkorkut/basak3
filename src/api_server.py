# src/api_server.py

from .sbert_index import SbertSearchIndex
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Dict, List
import uuid

from .nlp_user import parse_user_profile
from .ingest_pdf import extract_pregnancy_sentences
from .pregnancy_rules import categorize_sentence
from .decision_engine import decide
from .db import (
    init_db,
    upsert_document,
    insert_sentences,
    list_documents,
    count_sentences,
    fetch_sentences,
    get_document,
    link_document_ingredients,
    get_document_ingredients,
)
from .ingredients import extract_drug_metadata, find_interaction_evidence
from . import build_dataset
from .ml_model import train_model

app = FastAPI(title="Prospektüs NLP+ML API")

# --- CORS (geliştirme için açık) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # prod'da domain kısıtla
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Kök sayfa (karşılama) ---
@app.get("/", response_class=HTMLResponse)
async def root():
    return """
    <h2>Prospektüs NLP+ML API</h2>
    <p>API ayakta. Test için <a href="/docs">/docs</a> veya arayüz için <a href="/ui">/ui</a> sayfasını açın.</p>
    <ul>
      <li><code>/health</code> — sağlık kontrolü</li>
      <li><code>/upload</code> — PDF yükleme (POST)</li>
      <li><code>/list</code> — dokümanları listele (GET)</li>
      <li><code>/analyze</code> — analiz (POST)</li>
    </ul>
    """

# --- /ui altında statik arayüzü sun (ui/index.html olmalı) ---
app.mount("/ui", StaticFiles(directory="ui", html=True), name="ui")

# --- Bellek içi SBERT cache: doc_id -> SbertSearchIndex ---
DOC_INDEX: Dict[str, SbertSearchIndex] = {}

class AnalyzeBody(BaseModel):
    doc_id: str
    user_text: str

@app.on_event("startup")
async def on_startup():
    init_db()

@app.get("/health")
async def health():
    return {"ok": True}

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    contents = await file.read()
    tmp_path = f"/tmp/{uuid.uuid4()}.pdf"
    with open(tmp_path, "wb") as f:
        f.write(contents)

    raw_hits = extract_pregnancy_sentences(tmp_path)
    enriched: List[Dict] = []
    for h in raw_hits:
        cats = categorize_sentence(h["text"])
        enriched.append({**h, **cats})

    doc_id = str(uuid.uuid4())
    upsert_document(doc_id, file.filename)
    if enriched:
        insert_sentences(doc_id, enriched)
        DOC_INDEX[doc_id] = SbertSearchIndex([e.get("text", "") for e in enriched])
    # try to extract drug name and ingredients from raw text (first pages)
    try:
        from .ingest_pdf import fitz
        doc = fitz.open(tmp_path)
        text = "\n\n".join((doc[p].get_text() or "") for p in range(min(3, len(doc))))
        meta = extract_drug_metadata(text)
        if meta.get("name"):
            upsert_document(doc_id, file.filename, name=meta["name"])
        if meta.get("ingredients"):
            link_document_ingredients(doc_id, meta["ingredients"]) 
    except Exception:
        pass
    return {"doc_id": doc_id, "filename": file.filename, "sent_count": len(enriched)}

@app.get("/list")
async def list_docs():
    items = []
    for d in list_documents():
        items.append({
            "doc_id": d["doc_id"],
            "filename": d["filename"],
            "name": d.get("name"),
            "sent_count": count_sentences(d["doc_id"]),
        })
    return {"items": items}

@app.post("/analyze")
async def analyze(body: AnalyzeBody):
    doc = get_document(body.doc_id)
    if not doc:
        return {"error": "doc_id not found"}
    user = parse_user_profile(body.user_text)
    sentences = fetch_sentences(body.doc_id)
    result = decide(user, sentences)
    return {
        "user": user,
        "result": result,
        "doc": {"doc_id": body.doc_id, "filename": doc.get("filename")}
    }


class SearchBody(BaseModel):
    doc_id: str
    query: str
    topk: int = 3


@app.post("/search")
async def search(body: SearchBody):
    doc = get_document(body.doc_id)
    if not doc:
        return {"error": "doc_id not found"}
    if body.doc_id not in DOC_INDEX:
        enriched = fetch_sentences(body.doc_id)
        DOC_INDEX[body.doc_id] = SbertSearchIndex([e.get("text", "") for e in enriched])
    idx = DOC_INDEX[body.doc_id]
    hits = idx.query(body.query, topk=max(1, min(10, body.topk or 3)))
    enriched = fetch_sentences(body.doc_id)
    out = []
    for i, score in hits:
        if 0 <= i < len(enriched):
            r = enriched[i]
            out.append({
                "index": i,
                "score": score,
                "page": r.get("page"),
                "text": r.get("text"),
                "label": r.get("label"),
                "trimester": r.get("trimester"),
            })
    return {"items": out}


@app.get("/doc/{doc_id}/ingredients")
async def doc_ingredients(doc_id: str):
    doc = get_document(doc_id)
    if not doc:
        return {"error": "doc_id not found"}
    return {"doc": doc, "ingredients": get_document_ingredients(doc_id)}


class CompareBody(BaseModel):
    doc_ids: List[str]


@app.post("/compare")
async def compare(body: CompareBody):
    if not body.doc_ids or len(body.doc_ids) < 2:
        return {"error": "provide at least two doc_ids"}
    docs = [get_document(did) for did in body.doc_ids]
    if any(d is None for d in docs):
        return {"error": "one or more doc_id not found"}
    # gather terms per doc (name + ingredients)
    terms = {}
    for d in docs:
        did = d["doc_id"]
        t = [d.get("name")] if d.get("name") else []
        t += get_document_ingredients(did)
        terms[did] = [x for x in t if x]

    # find evidence across pairs using stored sentences
    evidence: List[Dict] = []
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            da, db = docs[i], docs[j]
            sa = fetch_sentences(da["doc_id"]) or []
            sb = fetch_sentences(db["doc_id"]) or []
            ev_a = find_interaction_evidence(sa, terms[db["doc_id"]])
            ev_b = find_interaction_evidence(sb, terms[da["doc_id"]])
            for ev in ev_a:
                evidence.append({"from": da["doc_id"], "against": db["doc_id"], **ev})
            for ev in ev_b:
                evidence.append({"from": db["doc_id"], "against": da["doc_id"], **ev})

    # summarize
    label_priority = {"contraindicated": 3, "avoid": 2, "caution": 1, "no_info": 0}
    final_label = "no_info"
    for ev in evidence:
        lab = ev.get("label") or "no_info"
        if label_priority.get(lab, 0) > label_priority.get(final_label, 0):
            final_label = lab
    return {"result": final_label, "evidence": evidence}


@app.post("/train")
async def train():
    try:
        # Dataseti (yeniden) oluştur
        build_dataset.main()
        # Modeli eğit
        info = train_model()
        return {"ok": True, "metrics": {"accuracy": info.get("accuracy")}, "model_path": info.get("path")}
    except Exception as e:
        return {"ok": False, "error": str(e)}
