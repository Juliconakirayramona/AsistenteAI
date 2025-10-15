# AsistenteAI
1) Objetivo del sistema

Crear un microservicio de IA que:

Responda preguntas frecuentes de onboarding (políticas, accesos, nómina, cursos obligatorios).

Recomiende el “siguiente paso” según el rol y el avance de la persona nueva.

Exponga una API para integrarse con Teams/Slack, Intranet y (opcional) tu dashboard de Power BI.

Suposiciones realistas

Base de FAQs en CSV/BD.

Tabla de “rutas de onboarding” por rol.

No dependemos de servicios externos de pago; usamos TF-IDF + similitud coseno (rápido, barato y explicable).

2) Historias de usuario (con criterios de aceptación)

HU1 – Consulta de FAQ
Como empleado nuevo, quiero preguntar dudas de inducción para obtener una respuesta inmediata.

CA1.1: Si existe una FAQ similar ≥ umbral (ej. 0.45), devuelve respuesta y fuente.

CA1.2: Si no hay match, responde “no encontré” + sugiere abrir ticket o fuente oficial.

CA1.3: Registra la interacción (pregunta, score, timestamp, usuario opcional).

HU2 – Recomendación de siguiente paso
Como empleado nuevo, quiero saber cuál es mi siguiente actividad en la ruta de onboarding según mi rol y progreso.

CA2.1: Dado {rol, pasos completados}, devuelve el siguiente paso con link y deadline sugerido.

CA2.2: Si no existe ruta para el rol, devuelve mensaje claro y sugiere contactar a RRHH.

HU3 – Métricas para RRHH
Como líder de nómina/RRHH, quiero ver métricas (preguntas más frecuentes, cobertura, NPS simple) para mejorar contenidos.

CA3.1: Endpoint que entregue agregados por periodo.

CA3.2: Exportable a Power BI (JSON/CSV).

3) Requerimientos no funcionales

Disponibilidad: 99% (servicio interno).

Latencia: P95 < 300 ms para /ask con <5k FAQs.

Seguridad: Logs sin datos sensibles; CORS controlado; autenticación por token interno.

Mantenibilidad: Código modular, tests básicos, artefactos versionados (joblib).

Observabilidad: Logging estructurado y conteos de uso.

4) Arquitectura (alto nivel)

API FastAPI: endpoints /ask, /recommend, /train, /metrics, /health.

Motor de búsqueda semántica “ligera”: TfidfVectorizer + similitud coseno para FAQs.

Módulo de reglas para recomendación de “siguiente paso” (mapea rol→ruta).

Almacenamiento:

CSV/SQLite para FAQs y rutas (fácil de empezar).

Artefactos ML: vectorizer.joblib, faq_matrix.joblib.

Logs en archivo/BD ligera (para métricas).

Integraciones: chatbot (Teams/Slack) o portal; Power BI consume /metrics.

FAQs (CSV/SQLite)

id (int), question (text), answer (text), category (text), source_url (text)

Rutas de onboarding (JSON/CSV)

role (text), steps (array ordenada de objetos: {id, title, link, due_days})

Logs (CSV/SQLite)

ts, user_id (nullable), question, answer_id (nullable), score, found (bool)

5) Diagrama de clases
classDiagram
    class FaqRepository {
      +load_faqs() : pd.DataFrame
      +save_faqs(df) : None
      +path : str
    }

    class VectorIndex {
      -vectorizer : TfidfVectorizer
      -matrix : sparse_matrix
      -ids : list<int>
      +train(faq_texts)
      +persist(dir)
      +load(dir)
      +query(text, top_k=5) : list<(id, score)>
    }

    class Recommender {
      -routes : dict
      +load_routes(path)
      +next_step(role, completed_steps) : Step | None
    }

    class QaService {
      -repo : FaqRepository
      -index : VectorIndex
      -recommender : Recommender
      +answer(question) : QaResult
      +recommend(role, completed) : StepResult
      +train() : TrainResult
    }

    class MetricsStore {
      +log_interaction(user, question, answer_id, score, found)
      +aggregate(period) : dict
    }

    QaService --> FaqRepository
    QaService --> VectorIndex
    QaService --> Recommender
    QaService --> MetricsStore

6) Modelo de datos (mínimo viable)

FAQs (CSV/SQLite)

id (int), question (text), answer (text), category (text), source_url (text)

Rutas de onboarding (JSON/CSV)

role (text), steps (array ordenada de objetos: {id, title, link, due_days})

Logs (CSV/SQLite)

ts, user_id (nullable), question, answer_id (nullable), score, found (bool)

7) API (contrato)

POST /ask → { question, user_id? }
Responde: { found, answer, answer_id?, score?, source_url?, suggestions? }

POST /recommend → { role, completed_step_ids: [] }
Responde: { has_next, next_step? }

POST /train → Reentrena TF-IDF desde el repositorio de FAQs.

GET /metrics?from=YYYY-MM-DD&to=YYYY-MM-DD → agregados para BI.

GET /health → { status: "ok" }