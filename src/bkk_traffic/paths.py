"""ที่อยู่ข้อมูลของโปรเจกต์

ภาพดิบอยู่ที่ data/raw/ ของโปรเจกต์ หรือโฟลเดอร์ที่ตั้งใน env BKK_DATA_DIR
(ใช้เมื่อไม่อยากให้ภาพหลายหมื่นไฟล์อยู่ใน OneDrive)
"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA = ROOT / "data"
RAW = Path(os.environ.get("BKK_DATA_DIR", DATA / "raw"))
BRONZE = DATA / "bronze"
SILVER = DATA / "silver"
GOLD = DATA / "gold"
CONFIG = ROOT / "config"
LABELS = ROOT / "labels"
