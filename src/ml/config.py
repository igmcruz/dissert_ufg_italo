import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent.parent

def carregar() -> dict:
    caminho = RAIZ / "src" / "config" / "parametros.json"
    with open(caminho, "r", encoding="utf-8") as f:
        return json.load(f)
