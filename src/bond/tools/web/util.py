import json

USER_AGENT = "Mozilla/5.0 (compatible; AgentWebTool/1.0)"
REQUEST_TIMEOUT = 15
MAX_DOWNLOAD_BYTES = 3_000_000
MAX_REDIRECTS = 5
TIME_RANGES = {"day": "d", "week": "w", "month": "m", "year": "y"}


def obj_to_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)
