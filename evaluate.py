import math
import statistics
import time

from api import bm25, vector, hybrid
from queries import QUERIES


def ranked_titles(hits, n=10):
    seen, out = set(), []
    for h in hits:
        t = h["_source"]["title"]
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out[:n]


def ndcg(ranked, relevant, n=10):
    dcg = sum(1 / math.log2(i + 2) for i, t in enumerate(ranked[:n]) if t in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), n)))
    return dcg / ideal if ideal else 0.0


def rr(ranked, relevant):
    for i, t in enumerate(ranked):
        if t in relevant:
            return 1 / (i + 1)
    return 0.0


modes = {"bm25": bm25, "vector": vector, "hybrid": hybrid}
bm25("warmup", 1)
vector("warmup", 1)

print(f"{len(QUERIES)} queries")
print("mode    nDCG@10   MRR     latency_ms(mean)  latency_ms(p95)")
for name, fn in modes.items():
    nd, rrs, lat = [], [], []
    for q, rel in QUERIES:
        t0 = time.perf_counter()
        hits = fn(q, 30)
        lat.append((time.perf_counter() - t0) * 1000)
        ranked = ranked_titles(hits)
        nd.append(ndcg(ranked, set(rel)))
        rrs.append(rr(ranked, set(rel)))
    lat_sorted = sorted(lat)
    p95 = lat_sorted[min(len(lat) - 1, int(0.95 * len(lat)))]
    print(f"{name:7} {statistics.mean(nd):.3f}     {statistics.mean(rrs):.3f}   "
          f"{statistics.mean(lat):8.1f}         {p95:8.1f}")
