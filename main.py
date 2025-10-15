from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import pandas as pd
import os, json, time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy import sparse
import joblib

DATA_DIR = os.environ.get("DATA_DIR", "./data")
ARTIFACTS_DIR = os.environ.get("ARTIFACTS_DIR", "./artifacts")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

FAQ_PATH = os.path.join(DATA_DIR, "faqs.csv")
ROUTES_PATH = os.path.join(DATA_DIR, "routes.json")
LOG_PATH = os.path.join(DATA_DIR, "logs.csv")

# ----------- Models (Pydantic) -----------
class AskRequest(BaseModel):
    question: str
    user_id: Optional[str] = None

class AskResponse(BaseModel):
    found: bool
    answer: Optional[str] = None
    answer_id: Optional[int] = None
    score: Optional[float] = None
    source_url: Optional[str] = None
    suggestions: Optional[List[str]] = None

class RecommendRequest(BaseModel):
    role: str
    completed_step_ids: List[str] = []

class Step(BaseModel):
    id: str
    title: str
    link: Optional[str] = None
    due_days: Optional[int] = None

class RecommendResponse(BaseModel):
    has_next: bool
    next_step: Optional[Step] = None
    message: Optional[str] = None

# ----------- Repositories -----------
class FaqRepository:
    def __init__(self, path: str):
        self.path = path

    def load_faqs(self) -> pd.DataFrame:
        if not os.path.exists(self.path):
            # seed minimal
            df = pd.DataFrame([
                {"id": 1, "question": "¿Cómo ingreso al correo corporativo?",
                 "answer": "Usa tu usuario @empresa y la clave temporal enviada por TI. Cambia la clave al primer ingreso.",
                 "category": "accesos", "source_url": "https://intranet/accesos"},
                {"id": 2, "question": "¿Cuáles son los cursos obligatorios de inducción?",
                 "answer": "Debes completar Ética, Seguridad y Protección de Datos en la plataforma LMS.",
                 "category": "formación", "source_url": "https://lms/induccion"},
                {"id": 3, "question": "¿Cuándo se paga la nómina?",
                 "answer": "La nómina se paga el último día hábil de cada quincena. Ver calendario en Intranet.",
                 "category": "nómina", "source_url": "https://intranet/nomina"}
            ])
            df.to_csv(self.path, index=False)
        return pd.read_csv(self.path)

    def save_faqs(self, df: pd.DataFrame) -> None:
        df.to_csv(self.path, index=False)

class MetricsStore:
    def __init__(self, path: str):
        self.path = path
        if not os.path.exists(self.path):
            pd.DataFrame(columns=["ts","user_id","question","answer_id","score","found"]).to_csv(self.path, index=False)

    def log_interaction(self, user_id: Optional[str], question: str, answer_id: Optional[int], score: Optional[float], found: bool):
        ts = int(time.time())
        row = pd.DataFrame([{"ts": ts, "user_id": user_id, "question": question,
                             "answer_id": answer_id, "score": score, "found": found}])
        row.to_csv(self.path, mode="a", header=False, index=False)

    def aggregate(self, start_ts: Optional[int]=None, end_ts: Optional[int]=None) -> Dict[str, Any]:
        df = pd.read_csv(self.path)
        if start_ts: df = df[df["ts"] >= start_ts]
        if end_ts: df = df[df["ts"] <= end_ts]
        total = len(df)
        found_rate = float(df["found"].mean()) if total else 0.0
        top_questions = df["question"].value_counts().head(10).to_dict()
        return {"total": total, "found_rate": found_rate, "top_questions": top_questions}

# ----------- Vector Index -----------
class VectorIndex:
    def __init__(self):
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.matrix: Optional[sparse.csr_matrix] = None
        self.ids: List[int] = []

    def train(self, faq_texts: List[str], ids: List[int]):
        self.vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1,2), min_df=1)
        self.matrix = self.vectorizer.fit_transform(faq_texts)
        self.ids = ids

    def persist(self, directory: str):
        joblib.dump(self.vectorizer, os.path.join(directory, "vectorizer.joblib"))
        joblib.dump(self.matrix, os.path.join(directory, "faq_matrix.joblib"))
        joblib.dump(self.ids, os.path.join(directory, "faq_ids.joblib"))

    def load(self, directory: str):
        self.vectorizer = joblib.load(os.path.join(directory, "vectorizer.joblib"))
        self.matrix = joblib.load(os.path.join(directory, "faq_matrix.joblib"))
        self.ids = joblib.load(os.path.join(directory, "faq_ids.joblib"))

    def is_ready(self) -> bool:
        return self.vectorizer is not None and self.matrix is not None and len(self.ids) == self.matrix.shape[0]

    def query(self, text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.is_ready():
            raise RuntimeError("Index not trained/loaded")
        q_vec = self.vectorizer.transform([text])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        top_idx = sims.argsort()[::-1][:top_k]
        results = [{"id": self.ids[i], "score": float(sims[i])} for i in top_idx]
        return results

# ----------- Recommender -----------
class Recommender:
    def __init__(self, path: str):
        self.path = path
        self.routes: Dict[str, List[Dict[str, Any]]] = {}

    def load_routes(self):
        if not os.path.exists(self.path):
            # seed minimal
            seed = {
              "analista_nomina": [
                {"id": "step1", "title": "Acceso a ERP Nómina", "link": "https://intranet/erp", "due_days": 1},
                {"id": "step2", "title": "Curso Seguridad Datos", "link": "https://lms/seguridad", "due_days": 3},
                {"id": "step3", "title": "Política Horas Extra", "link": "https://intranet/politicas", "due_days": 5}
              ],
              "operativo": [
                {"id": "step1", "title": "Entrega de EPP", "link": "https://intranet/epp", "due_days": 1}
              ]
            }
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(seed, f, ensure_ascii=False, indent=2)
        with open(self.path, "r", encoding="utf-8") as f:
            self.routes = json.load(f)

    def next_step(self, role: str, completed_ids: List[str]) -> Optional[Dict[str, Any]]:
        route = self.routes.get(role)
        if not route:
            return None
        for step in route:
            if step["id"] not in completed_ids:
                return step
        return None

# ----------- Service Layer -----------
class QaService:
    def __init__(self, repo: FaqRepository, index: VectorIndex, rec: Recommender, metrics: MetricsStore):
        self.repo = repo
        self.index = index
        self.rec = rec
        self.metrics = metrics

    def train(self):
        df = self.repo.load_faqs()
        texts = (df["question"].fillna("") + " " + df["answer"].fillna("")).tolist()
        ids = df["id"].tolist()
        self.index.train(texts, ids)
        self.index.persist(ARTIFACTS_DIR)
        return {"faqs": len(ids)}

    def answer(self, question: str, user_id: Optional[str]) -> AskResponse:
        # Lazy load if needed
        if not self.index.is_ready():
            try:
                self.index.load(ARTIFACTS_DIR)
            except Exception:
                self.train()

        df = self.repo.load_faqs()
        candidates = self.index.query(question, top_k=5)
        best = candidates[0]
        row = df[df["id"] == best["id"]].iloc[0] if not df[df["id"] == best["id"]].empty else None
        found = bool(row is not None and best["score"] >= 0.45)
        if found:
            resp = AskResponse(
                found=True,
                answer=row["answer"],
                answer_id=int(row["id"]),
                score=best["score"],
                source_url=row.get("source_url", None)
            )
        else:
            suggestions = df["question"].head(3).tolist()
            resp = AskResponse(
                found=False,
                answer="No encontré una respuesta con suficiente confianza.",
                suggestions=suggestions
            )

        self.metrics.log_interaction(user_id, question, resp.answer_id if resp.found else None, best["score"], resp.found)
        return resp

    def recommend(self, role: str, completed: List[str]) -> RecommendResponse:
        self.rec.load_routes()
        nxt = self.rec.next_step(role, completed)
        if not nxt:
            return RecommendResponse(has_next=False, message="No hay pasos pendientes o no existe ruta para el rol proporcionado.")
        return RecommendResponse(has_next=True, next_step=Step(**nxt))

# ----------- FastAPI App -----------
app = FastAPI(title="Onboarding Assistant")

repo = FaqRepository(FAQ_PATH)
index = VectorIndex()
rec = Recommender(ROUTES_PATH)
metrics = MetricsStore(LOG_PATH)
service = QaService(repo, index, rec, metrics)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/train")
def train():
    result = service.train()
    return {"status": "trained", "details": result}

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not req.question or len(req.question.strip()) < 3:
        raise HTTPException(status_code=400, detail="Pregunta demasiado corta.")
    return service.answer(req.question.strip(), req.user_id)

@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    return service.recommend(req.role, req.completed_step_ids)

@app.get("/metrics")
def get_metrics(frm: Optional[int]=None, to: Optional[int]=None):
    return metrics.aggregate(frm, to)
