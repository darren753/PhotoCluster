from pathlib import Path

def save_folder(path: str, file: str):
    with open(file, 'w', encoding='utf-8') as f:
        f.write(path)

def load_folder(file: str, default: str) -> str:
    try:
        with open(file, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except Exception:
        return default
