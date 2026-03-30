import os
import requests
from typing import List, Dict, Any


class GoogleSearchError(Exception):
    pass


def search_google(query: str, num_results: int = 5) -> List[Dict[str, Any]]:
    """
    Search Google using Google Custom Search JSON API.
    Returns a list of dicts with: title, link, snippet.
    """
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    cse_id = os.getenv("GOOGLE_CSE_ID", "").strip()

    if not api_key or not cse_id:
        raise GoogleSearchError(
            "GOOGLE_API_KEY or GOOGLE_CSE_ID is missing. "
            "Put them in your .env file."
        )

    url = "https://www.googleapis.com/customsearch/v1"
    params = {
        "key": api_key,
        "cx": cse_id,
        "q": query,
        "num": max(1, min(num_results, 10)),
        "hl": "ar",
        "safe": "active",
    }

    try:
        response = requests.get(url, params=params, timeout=20)
        response.raise_for_status()
    except requests.RequestException as e:
        raise GoogleSearchError(f"Google search request failed: {e}") from e

    data = response.json()
    items = data.get("items", [])

    results = []
    for item in items:
        results.append(
            {
                "title": item.get("title", ""),
                "link": item.get("link", ""),
                "snippet": item.get("snippet", ""),
            }
        )

    return results


def format_google_results(results: List[Dict[str, Any]]) -> str:
    """
    Convert Google results into a prompt-friendly text block.
    """
    if not results:
        return "لا توجد نتائج Google متاحة."

    lines = []
    for i, item in enumerate(results, start=1):
        lines.append(
            f"[{i}] العنوان: {item.get('title', '')}\n"
            f"الرابط: {item.get('link', '')}\n"
            f"الوصف: {item.get('snippet', '')}"
        )

    return "\n\n".join(lines)