"""The "built at" time in the index files only moves when something else in the file did.

Otherwise a refresh with no new games would change two files and nothing in them, and the
morning update would push for no reason.
"""
import json


def keep_if_same(path, index: dict) -> dict:
    """index, with the old generated_at when the file on disk says the same otherwise."""
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return index
    if not isinstance(old, dict) or "generated_at" not in old:
        return index
    new = json.loads(json.dumps(index))
    same = {**new, "generated_at": None} == {**old, "generated_at": None}
    return {**index, "generated_at": old["generated_at"]} if same else index
