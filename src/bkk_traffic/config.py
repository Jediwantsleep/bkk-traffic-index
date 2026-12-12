"""อ่านค่าตั้งของ pipeline จาก config/pipeline.toml"""
import tomllib
from pathlib import Path

from bkk_traffic.paths import CONFIG

FOUR_WHEEL = ("car", "bus", "truck")  # SUV/กระบะมักถูกจัดเป็น truck จึงรวมเป็น "รถ 4 ล้อ" (ดู reports/detector_pilot.md)
CLASSES = ("car", "bus", "truck", "motorcycle", "bicycle", "person")


def load(path: Path | None = None) -> dict:
    with open(path or CONFIG / "pipeline.toml", "rb") as f:
        cfg = tomllib.load(f)
    missing = set(CLASSES) - set(cfg["thresholds"])
    if missing:
        raise ValueError(f"config ขาด threshold ของคลาส: {sorted(missing)}")
    return cfg
