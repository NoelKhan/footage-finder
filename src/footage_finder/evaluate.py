"""recall@k for BM25-only, embedding-only and hybrid ranking on a labelled query set.

evals/queries.yaml holds natural-language queries. Each names the tags a relevant shot must all
carry (`need`), using the tags a human labeller wrote for every shot in samples/library.yaml,
so the relevant set comes from what is in the picture, never from what a model said about it.
`relevant:` can list extra shot keys by hand.

recall@k for one query = relevant shots in the top k / relevant shots (capped at k), averaged.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import yaml

from .search import Searcher


@dataclass
class Query:
    q: str
    relevant: List[str]


def shot_tags(library: Path) -> Dict[str, set]:
    clips = yaml.safe_load(Path(library).read_text())["clips"]
    return {"%s#%d" % (c["name"], i): set(s.get("tags", [])) for c in clips for i, s in enumerate(c["shots"])}


def load_queries(path: Path, library: Path) -> List[Query]:
    tags = shot_tags(library)
    out = []
    for n, item in enumerate(yaml.safe_load(Path(path).read_text())["queries"], 1):
        need = set(item.get("need", []))
        rel = sorted(k for k, t in tags.items() if need and need <= t) + list(item.get("relevant", []))
        if not rel:
            raise ValueError("query %d (%r) matches no shot" % (n, item["q"]))
        unknown = [k for k in item.get("relevant", []) if k not in tags]
        if unknown:
            raise ValueError("query %d lists unknown shots %s" % (n, unknown))
        out.append(Query(item["q"], sorted(set(rel))))
    return out


def run(queries: Sequence[Query], searcher: Searcher, modes: Sequence[str], k: int = 10) -> Dict[str, dict]:
    results: Dict[str, dict] = {}
    for mode in modes:
        per = []
        for q in queries:
            got = [h.shot.key for h in searcher.search(q.q, k=k, mode=mode)]
            rel = set(q.relevant)
            found = [g for g in got if g in rel]
            first = next((i for i, g in enumerate(got, 1) if g in rel), None)
            per.append(
                {
                    "q": q.q,
                    "relevant": len(rel),
                    "found": len(found),
                    "recall": len(found) / min(len(rel), k),
                    "first": first,
                    "top": got[:3],
                }
            )
        n = len(per) or 1
        results[mode] = {
            "recall@%d" % k: round(sum(p["recall"] for p in per) / n, 3),
            "hit@%d" % k: round(sum(1 for p in per if p["first"]) / n, 3),
            "mrr": round(sum(1.0 / p["first"] for p in per if p["first"]) / n, 3),
            "queries": per,
        }
    return results


def report(results: Dict[str, dict], k: int = 10, title: str = "footage-finder eval") -> str:
    modes = list(results)
    lines = ["# %s" % title, "", "| mode | recall@%d | hit@%d | MRR |" % (k, k), "|---|---|---|---|"]
    for m in modes:
        r = results[m]
        lines.append("| %s | %.3f | %.3f | %.3f |" % (m, r["recall@%d" % k], r["hit@%d" % k], r["mrr"]))
    lines += ["", "| query | relevant | " + " | ".join("%s found" % m for m in modes) + " |"]
    lines.append("|---|---|" + "---|" * len(modes))
    first = results[modes[0]]["queries"]
    for i, q in enumerate(first):
        cells = ["%d" % results[m]["queries"][i]["found"] for m in modes]
        lines.append("| %s | %d | %s |" % (q["q"], q["relevant"], " | ".join(cells)))
    return "\n".join(lines) + "\n"
