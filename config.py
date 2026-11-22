import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().with_name(".env"))

WORKSPACE = os.getenv("AWB_WORKSPACE") or str(Path(__file__).resolve().parent / "workspace")

MAX_WORKER_STEPS = 150
MAX_REPAIR_ATTEMPTS = 3
MAX_EVIDENCE_FILE_SIZE = 30_000

os.makedirs(WORKSPACE, exist_ok=True)
