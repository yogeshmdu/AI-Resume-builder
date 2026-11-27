"""Curated technical skill taxonomy, aliases, action verbs, and ATS heuristics."""

from __future__ import annotations

# Canonical skill -> alias set (lowercase)
SKILL_SYNONYMS: dict[str, set[str]] = {
    "Python": {"python", "python3", "py", "cpython"},
    "FastAPI": {"fastapi"},
    "Django": {"django", "drf", "django rest framework"},
    "Flask": {"flask"},
    "SQL": {"sql", "tsql", "plsql", "pl/sql"},
    "PostgreSQL": {"postgresql", "postgres", "psql"},
    "MySQL": {"mysql"},
    "MongoDB": {"mongodb", "mongo"},
    "Redis": {"redis"},
    "Elasticsearch": {"elasticsearch", "elastic search", "opensearch"},
    "SQLite": {"sqlite", "sqlite3"},
    "JavaScript": {"javascript", "js", "es6", "ecmascript"},
    "TypeScript": {"typescript", "ts"},
    "React": {"react", "reactjs", "react.js"},
    "Next.js": {"nextjs", "next.js"},
    "Node.js": {"nodejs", "node.js", "node"},
    "Go": {"golang", "go lang"},
    "Rust": {"rust", "rustlang"},
    "Java": {"java", "jdk", "spring", "spring boot"},
    "C++": {"c++", "cpp"},
    "C#": {"c#", "csharp", ".net", "dotnet"},
    "Docker": {"docker", "dockerfile", "containerization"},
    "Kubernetes": {"kubernetes", "k8s", "eks", "gke", "aks", "helm"},
    "Terraform": {"terraform", "tf", "iac", "infrastructure as code"},
    "AWS": {"aws", "amazon web services", "ec2", "s3", "lambda", "ecs", "rds", "bedrock", "sagemaker"},
    "GCP": {"gcp", "google cloud", "google cloud platform", "bigquery", "vertex ai", "cloud run"},
    "Azure": {"azure", "microsoft azure", "azure openai"},
    "CI/CD": {"ci/cd", "cicd", "github actions", "gitlab ci", "jenkins", "circleci"},
    "Linux": {"linux", "ubuntu", "debian", "bash", "shell scripting"},
    "Git": {"git", "github", "gitlab", "bitbucket"},
    "PyTorch": {"pytorch", "torch"},
    "TensorFlow": {"tensorflow", "tf2", "keras"},
    "Scikit-Learn": {"scikit-learn", "sklearn", "scikit learn"},
    "Pandas": {"pandas"},
    "NumPy": {"numpy"},
    "LLM": {"llm", "llms", "large language models", "large language model", "generative ai", "genai", "gen ai"},
    "RAG": {"rag", "retrieval augmented generation", "retrieval-augmented generation"},
    "LangChain": {"langchain", "langgraph"},
    "LlamaIndex": {"llamaindex", "llama-index"},
    "Hugging Face": {"huggingface", "hugging face", "transformers"},
    "OpenAI API": {"openai", "openai api", "gpt-4", "gpt-4o"},
    "Gemini API": {"gemini", "gemini api", "google genai"},
    "Prompt Engineering": {"prompt engineering", "prompting", "few-shot", "chain-of-thought"},
    "Fine-Tuning": {"fine-tuning", "finetuning", "lora", "qlora", "peft", "rlhf"},
    "Vector Databases": {"vector database", "vector databases", "pinecone", "qdrant", "weaviate", "chroma", "chromadb", "milvus", "faiss", "pgvector"},
    "NLP": {"nlp", "natural language processing", "spacy", "nltk", "bm25", "tf-idf", "tfidf"},
    "Computer Vision": {"computer vision", "opencv", "yolo", "cnn"},
    "MLOps": {"mlops", "mlflow", "kubeflow", "weights & biases", "wandb", "model serving"},
    "Apache Spark": {"spark", "pyspark", "apache spark"},
    "Apache Kafka": {"kafka", "apache kafka", "event streaming"},
    "Airflow": {"airflow", "apache airflow"},
    "dbt": {"dbt", "data build tool"},
    "Snowflake": {"snowflake"},
    "GraphQL": {"graphql"},
    "REST APIs": {"rest", "rest api", "rest apis", "restful", "openapi", "swagger"},
    "gRPC": {"grpc", "protobuf"},
    "Microservices": {"microservices", "microservice", "distributed systems"},
    "System Design": {"system design", "high availability", "scalability", "caching"},
    "Testing & QA": {"pytest", "unittest", "tdd", "integration testing", "unit testing", "playwright", "selenium"},
    "Observability": {"prometheus", "grafana", "datadog", "opentelemetry", "sentry", "logging"},
    "Security": {"oauth", "oauth2", "jwt", "rbac", "soc2", "owasp", "iam"},
    "Agile & Product": {"agile", "scrum", "kanban", "jira", "stakeholder management"},
    "Data Visualization": {"tableau", "power bi", "powerbi", "matplotlib", "plotly"},
    "Pydantic": {"pydantic"},
    "Asyncio": {"asyncio", "async/await", "concurrency"},
}

ALIAS_TO_CANONICAL: dict[str, str] = {}
for _canonical, _aliases in SKILL_SYNONYMS.items():
    ALIAS_TO_CANONICAL[_canonical.lower()] = _canonical
    for _alias in _aliases:
        ALIAS_TO_CANONICAL[_alias.lower()] = _canonical


STRONG_ACTION_VERBS: set[str] = {
    "accelerated", "architected", "automated", "boosted", "built", "championed",
    "consolidated", "constructed", "converted", "created", "cut", "decreased",
    "delivered", "deployed", "designed", "developed", "devised", "diagnosed",
    "directed", "doubled", "drove", "eliminated", "engineered", "enhanced",
    "established", "evaluated", "executed", "expanded", "expedited", "extracted",
    "formulated", "founded", "generated", "guided", "halved", "headed",
    "identified", "implemented", "improved", "increased", "initiated", "innovated",
    "instituted", "integrated", "introduced", "invented", "launched", "led",
    "leveraged", "lowered", "managed", "maximized", "mentored", "migrated",
    "minimized", "modeled", "modernized", "monitored", "negotiated", "optimized",
    "orchestrated", "overhauled", "partnered", "pioneered", "planned", "predicted",
    "produced", "programmed", "prototyped", "published", "re-architected",
    "rebuilt", "recommended", "redesigned", "reduced", "refactored", "remediated",
    "replaced", "researched", "resolved", "restructured", "revamped", "saved",
    "scaled", "secured", "shipped", "simplified", "solved", "spearheaded",
    "standardized", "streamlined", "strengthened", "structured", "supervised",
    "surpassed", "synthesized", "tested", "trained", "transformed", "tripled",
    "troubleshot", "tuned", "unified", "upgraded", "validated", "visualized",
}

WEAK_PHRASES_AND_CLICHES: set[str] = {
    "responsible for", "duties included", "worked on", "helped with",
    "assisted with", "tasked with", "participated in", "involved in",
    "hard worker", "hardworking", "team player", "go-getter", "self-starter",
    "detail-oriented", "detail oriented", "results-driven", "synergy",
    "think outside the box", "passionate about", "proven track record",
    "various tasks", "etc.", "references available upon request",
}

SECTION_PATTERNS: dict[str, tuple[str, ...]] = {
    "summary": ("summary", "professional summary", "profile", "about", "objective", "executive summary"),
    "skills": ("skills", "technical skills", "core competencies", "technologies", "tech stack", "tools & technologies"),
    "experience": ("experience", "work experience", "professional experience", "employment", "career history"),
    "projects": ("projects", "key projects", "selected projects", "personal projects", "open source"),
    "education": ("education", "academic background", "academics", "qualifications"),
    "certifications": ("certifications", "licenses", "certificates", "credentials", "awards"),
}

STOPWORDS: set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "we", "you", "your", "our", "they", "their", "this", "these",
    "those", "can", "could", "should", "would", "may", "might", "must", "shall",
    "about", "above", "across", "after", "against", "all", "also", "among", "any",
    "both", "but", "during", "each", "either", "few", "more", "most", "other",
    "over", "same", "some", "such", "than", "then", "there", "through", "under",
    "until", "up", "very", "what", "when", "where", "which", "while", "who", "into",
    "per", "via", "using", "used", "use", "work", "working", "role", "team", "join",
    "looking", "seeking", "strong", "ability", "experience", "years", "year",
}
