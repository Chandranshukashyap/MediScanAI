import os
from urllib.parse import urlparse

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv(override=True)

RAW_DATABASE_URL = (os.getenv("DATABASE_URL") or "").strip()
if not RAW_DATABASE_URL:
    raise RuntimeError("DATABASE_URL .env ya Render Environment me missing hai.")

# Render/Heroku purana postgres:// de to SQLAlchemy ke liye postgresql:// me badal do
if RAW_DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = RAW_DATABASE_URL.replace("postgres://", "postgresql+psycopg2://", 1)
elif RAW_DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = RAW_DATABASE_URL.replace("postgresql://", "postgresql+psycopg2://", 1)
else:
    DATABASE_URL = RAW_DATABASE_URL

if DATABASE_URL.startswith("sqlite"):
    DB_TYPE = "sqlite"
elif DATABASE_URL.startswith("mysql"):
    DB_TYPE = "mysql"
elif DATABASE_URL.startswith("postgresql"):
    DB_TYPE = "postgresql"
else:
    DB_TYPE = "database"

try:
    DB_NAME = urlparse(DATABASE_URL).path.lstrip("/") or "mediscan_db"
except Exception:
    DB_NAME = "mediscan_db"

connect_args = {}
if DB_TYPE == "sqlite":
    connect_args = {"check_same_thread": False}
elif (
    DB_TYPE == "postgresql"
    and "sslmode=" not in DATABASE_URL.lower()
    and "localhost" not in DATABASE_URL.lower()
    and "127.0.0.1" not in DATABASE_URL.lower()
):
    connect_args = {"sslmode": "require"}

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=300,
    connect_args=connect_args,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()