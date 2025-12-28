import hashlib
import json
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import requests


class SQLiteCache:
    def __init__(self, path: str = "jdm_cache.sqlite"):
        self.conn = sqlite3.connect(path)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS cache (
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL
            )
        """)
        self.conn.commit()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        cur = self.conn.execute("SELECT v FROM cache WHERE k = ?", (key,))
        row = cur.fetchone()
        return json.loads(row[0]) if row else None

    def set(self, key: str, value: Dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO cache (k, v) VALUES (?, ?)",
            (key, json.dumps(value, ensure_ascii=False))
        )
        self.conn.commit()


def stable_key(*parts: str) -> str:
    raw = "||".join(parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


# =========================
# Normalisation & singulier
# =========================
def _normalize_apostrophes(s: str) -> str:
    return s.replace("’", "'").strip()

def to_singular_fr(word: str) -> str:
    """
    Heuristique simple FR. Objectif: augmenter la probabilité d'exister dans JDM.
    """
    w = word.strip()
    lw = w.lower()

    if len(w) <= 3:
        return w

    if lw.endswith("eaux") and len(w) > 4:
        return w[:-1]  # enlève seulement x

    if lw.endswith("aux") and len(w) > 4:
        return w[:-3] + "al"

    # pluriel régulier en -s (éviter certains suffixes)
    if lw.endswith("s") and not lw.endswith(("us", "ss", "is")) and len(w) > 4:
        return w[:-1]

    return w

def singularize_phrase_fr(term: str) -> str:
    """
    Si expression multi-mots, on singularise seulement le dernier token.
    """
    t = _normalize_apostrophes(term)
    parts = t.split()
    if len(parts) >= 2:
        parts[-1] = to_singular_fr(parts[-1])
        return " ".join(parts)
    return to_singular_fr(t)


class JDMv0Client:
    """
    Client robuste pour https://jdm-api.demo.lirmm.fr/v0/
    - cache SQLite
    - sleep entre requêtes
    - retries backoff
    - normalisation apostrophes
    - fallback singulier si résultats vides
    """
    def __init__(
        self,
        base_url: str = "https://jdm-api.demo.lirmm.fr/v0/",
        cache_path: str = "jdm_cache.sqlite",
        sleep_s: float = 0.25,
        timeout_s: int = 25,
        max_retries: int = 4,
        verbose: bool = False,
    ):
        if not base_url.endswith("/"):
            base_url += "/"
        self.base_url = base_url
        self.cache = SQLiteCache(cache_path)
        self.sleep_s = sleep_s
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.verbose = verbose

    def _get_json(self, url: str, cache_key: str) -> Any:
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        last_err = None
        for attempt in range(self.max_retries):
            try:
                time.sleep(self.sleep_s)
                r = requests.get(url, timeout=self.timeout_s)
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(self.sleep_s * (2 ** attempt))
                    continue
                r.raise_for_status()
                data = r.json()
                self.cache.set(cache_key, data)
                return data
            except Exception as e:
                last_err = e
                time.sleep(self.sleep_s * (2 ** attempt))

        raise RuntimeError(f"JDM API error: {url} / last={last_err}")

    # ---------- endpoints v0 ----------
    def node_by_name(self, node_name: str) -> Dict[str, Any]:
        name = _normalize_apostrophes(node_name)
        q = quote(name, safe="")
        url = f"{self.base_url}node_by_name/{q}"
        ck = stable_key("node_by_name", name)
        data = self._get_json(url, ck)
        return data if isinstance(data, dict) else {}

    def node_by_id(self, node_id: int) -> Dict[str, Any]:
        url = f"{self.base_url}node_by_id/{node_id}"
        ck = stable_key("node_by_id", str(node_id))
        data = self._get_json(url, ck)
        return data if isinstance(data, dict) else {}

    def relations_from(self, node_name: str, type_id: int, min_weight: int = 1) -> Any:
        name = _normalize_apostrophes(node_name)
        q = quote(name, safe="")
        url = f"{self.base_url}relations/from/{q}?types_ids={type_id}&min_weight={min_weight}"
        ck = stable_key("relations_from", name, str(type_id), str(min_weight))
        return self._get_json(url, ck)

    def relations_to(self, node_name: str, type_id: int, min_weight: int = 1) -> Any:
        name = _normalize_apostrophes(node_name)
        q = quote(name, safe="")
        url = f"{self.base_url}relations/to/{q}?types_ids={type_id}&min_weight={min_weight}"
        ck = stable_key("relations_to", name, str(type_id), str(min_weight))
        return self._get_json(url, ck)

    def relation_from_to(self, node1: str, type_id: int, node2: str) -> Any:
        n1 = _normalize_apostrophes(node1)
        n2 = _normalize_apostrophes(node2)
        q1 = quote(n1, safe="")
        q2 = quote(n2, safe="")
        url = f"{self.base_url}relations/from/{q1}/to/{q2}?types_ids={type_id}"
        ck = stable_key("relation_from_to", n1, n2, str(type_id))
        return self._get_json(url, ck)

    # ---------- helpers ----------
    @staticmethod
    def _extract_relations(payload: Any) -> List[Dict[str, Any]]:
        if isinstance(payload, list):
            return [x for x in payload if isinstance(x, dict)]
        if isinstance(payload, dict):
            if "relations" in payload and isinstance(payload["relations"], list):
                return [x for x in payload["relations"] if isinstance(x, dict)]
            for k in ("data", "edges", "results"):
                if k in payload and isinstance(payload[k], list):
                    return [x for x in payload[k] if isinstance(x, dict)]
        return []

    def top_neighbors_from(self, node_name: str, type_id: int, top_k: int = 50, min_weight: int = 1) -> List[Tuple[str, float]]:
        payload = self.relations_from(node_name, type_id, min_weight=min_weight)
        rels = self._extract_relations(payload)

        out: List[Tuple[str, float]] = []
        for r in rels:
            node2_id = r.get("node2_id") or r.get("node2") or r.get("target_id")
            w = r.get("weight") or r.get("w") or 0
            if node2_id is None:
                continue
            try:
                w = float(w)
            except Exception:
                continue

            try:
                node2 = self.node_by_id(int(node2_id))
                name = node2.get("name") or node2.get("node_name") or node2.get("label")
                if name:
                    out.append((str(name), w))
            except Exception:
                continue

        out.sort(key=lambda x: x[1], reverse=True)
        return out[:top_k]

    # =========
    # NOUVEAU: fallback singulier si vide
    # =========
    def top_neighbors_from_smart(
        self,
        node_name: str,
        type_id: int,
        top_k: int = 50,
        min_weight: int = 1,
    ) -> Tuple[str, List[Tuple[str, float]]]:
        """
        Retourne (nom_utilisé, voisins).
        Essaie node_name, puis si résultat vide -> singulier.
        """
        name0 = _normalize_apostrophes(node_name)
        neigh0 = self.top_neighbors_from(name0, type_id, top_k=top_k, min_weight=min_weight)

        if len(neigh0) > 0:
            return name0, neigh0

        # fallback singulier
        name1 = singularize_phrase_fr(name0)
        if name1 != name0:
            neigh1 = self.top_neighbors_from(name1, type_id, top_k=top_k, min_weight=min_weight)
            if len(neigh1) > 0 and self.verbose:
                print(f"[FALLBACK] neighbors_from: '{name0}' -> '{name1}' (found {len(neigh1)})")
            return name1, neigh1

        return name0, neigh0

    def direct_edge_weight(self, A: str, type_id: int, B: str) -> float:
        payload = self.relation_from_to(A, type_id, B)
        rels = self._extract_relations(payload)
        if not rels:
            return 0.0

        best = 0.0
        for r in rels:
            w = r.get("weight") or r.get("w") or 0
            try:
                w = float(w)
            except Exception:
                continue
            if w > best:
                best = w
        return best

    # =========
    # NOUVEAU: fallback singulier pour edge
    # =========
    def direct_edge_weight_smart(self, A: str, type_id: int, B: str) -> Tuple[Tuple[str, str], float]:
        """
        Retourne ((A_used, B_used), weight).
        Essaie (A,B) puis (singA,B) puis (A,singB) puis (singA,singB).
        """
        A0 = _normalize_apostrophes(A)
        B0 = _normalize_apostrophes(B)

        w = self.direct_edge_weight(A0, type_id, B0)
        if w != 0.0:
            return (A0, B0), w

        A1 = singularize_phrase_fr(A0)
        B1 = singularize_phrase_fr(B0)

        # (singA, B)
        if A1 != A0:
            w = self.direct_edge_weight(A1, type_id, B0)
            if w != 0.0 and self.verbose:
                print(f"[FALLBACK] edge: ('{A0}','{B0}') -> ('{A1}','{B0}') weight={w}")
            if w != 0.0:
                return (A1, B0), w

        # (A, singB)
        if B1 != B0:
            w = self.direct_edge_weight(A0, type_id, B1)
            if w != 0.0 and self.verbose:
                print(f"[FALLBACK] edge: ('{A0}','{B0}') -> ('{A0}','{B1}') weight={w}")
            if w != 0.0:
                return (A0, B1), w

        # (singA, singB)
        if A1 != A0 or B1 != B0:
            w = self.direct_edge_weight(A1, type_id, B1)
            if w != 0.0 and self.verbose:
                print(f"[FALLBACK] edge: ('{A0}','{B0}') -> ('{A1}','{B1}') weight={w}")
            if w != 0.0:
                return (A1, B1), w

        return (A0, B0), 0.0
