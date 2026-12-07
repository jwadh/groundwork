"""Step 5: who is allowed to see what.

Each user has a list of permission spaces (data/users.json). Each chunk carries
the space of its document (Step 2). Search only looks at chunks in the user's
spaces, so restricted text never reaches the LLM.

Why filter BEFORE search, not after the answer?
  - After the answer is too late: the model has already read the secret.
  - The prompt can't protect it: Step 4 showed the model shares confidential
    text even when the text itself says "do not share".
"""
from __future__ import annotations

import json
from pathlib import Path

USERS_FILE = Path(__file__).resolve().parent.parent / "data" / "users.json"


def load_users(path: Path = USERS_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["users"]


def allowed_spaces(user: str, users: dict | None = None) -> set[str]:
    """Spaces this user may see. Unknown users get NOTHING (fail closed, not open)."""
    users = users if users is not None else load_users()
    return set(users.get(user, {}).get("spaces", []))
