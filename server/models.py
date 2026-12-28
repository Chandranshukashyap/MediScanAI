from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Integer, JSON, String, Text
from db import Base


class MedicineScan(Base):
    __tablename__ = "medicine_scans"

    id = Column(Integer, primary_key=True, index=True)
    normalized_name = Column(String(255), index=True, nullable=False)
    medicine_name = Column(String(255), nullable=False)
    language = Column(String(30), index=True, default="hinglish")
    scan_type = Column(String(20), default="text")
    identification_status = Column(String(30), default="identified")

    composition = Column(JSON, nullable=False)
    uses = Column(JSON, nullable=False)
    general_dosage = Column(Text, nullable=False)
    side_effects = Column(JSON, nullable=False)
    precautions = Column(JSON, nullable=False)
    voice_script = Column(Text, nullable=False)
    disclaimer = Column(Text, nullable=False)

    rating = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class ScanCache(Base):
    __tablename__ = "scan_cache"

    cache_key = Column(String(255), primary_key=True, index=True)
    medicine_name = Column(String(255), nullable=True)
    detected_type = Column(String(50), nullable=True)
    data_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))