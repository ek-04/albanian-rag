import time
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse
from opensearchpy import OpenSearch
from sentence_transformers import SentenceTransformer

INDEX = "sq_docs"
FIELDS = ["title", "text", "url", "source"]

client = OpenSearch(hosts=[{"host": "localhost", "port": 9200}], use_ssl=False)
model = SentenceTransformer("intfloat/multilingual-e5-small")
app = FastAPI(title="Albanian Search and QA")


def bm25(q, k):
    body = {"size": k, "_source": FIELDS,
            "query": {"multi_match": {"query": q, "fields": ["title^2", "text"]}}}
    return client.search(index=INDEX, body=body)["hits"]["hits"]


def vector(q, k):
    v = model.encode(["query: " + q], normalize_embeddings=True)[0].tolist()
    body = {"size": k, "_source": FIELDS,
            "query": {"knn": {"embedding": {"vector": v, "k": k}}}}
    return client.search(index=INDEX, body=body)["hits"]["hits"]


def hybrid(q, k, c=60):
    # Reciprocal Rank Fusion of the BM25 and vector rankings
    scores, docs = {}, {}
    for hits in (bm25(q, 50), vector(q, 50)):
        for rank, h in enumerate(hits):
            scores[h["_id"]] = scores.get(h["_id"], 0) + 1 / (c + rank + 1)
            docs[h["_id"]] = h
    best = sorted(scores, key=scores.get, reverse=True)[:k]
    out = []
    for i in best:
        h = docs[i]
        h["_score"] = scores[i]
        out.append(h)
    return out


def run_search(q, mode, k):
    if mode == "bm25":
        return bm25(q, k)
    if mode == "vector":
        return vector(q, k)
    return hybrid(q, k)


@app.get("/search")
def search(q: str, mode: str = Query("hybrid", pattern="^(bm25|vector|hybrid)$"),
           k: int = 10):
    t0 = time.perf_counter()
    hits = run_search(q, mode, k)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "query": q, "mode": mode, "latency_ms": ms,
        "results": [{
            "id": h["_id"],
            "title": h["_source"]["title"],
            "snippet": h["_source"]["text"][:300],
            "url": h["_source"]["url"],
            "score": round(h["_score"], 4),
        } for h in hits],
    }


PAGE = """
<!doctype html>
<html><head><meta charset="utf-8"><title>Kerkim ne shqip</title>
<style>
body{font-family:sans-serif;max-width:800px;margin:30px auto;padding:0 12px}
input[type=text]{width:60%;padding:8px;font-size:16px}
select,button{padding:8px;font-size:16px}
.r{margin:16px 0;padding-bottom:10px;border-bottom:1px solid #ddd}
.r a{font-size:18px;font-weight:bold}
.m{color:#666;font-size:13px}
</style></head><body>
<h2>Kerkim ne shqip (Albanian search)</h2>
<input id="q" type="text" placeholder="Shkruaj kerkimin ketu...">
<select id="mode">
<option value="hybrid">hybrid</option>
<option value="bm25">bm25</option>
<option value="vector">vector</option>
</select>
<button onclick="go()">Search</button>
<div id="meta" class="m"></div>
<div id="out"></div>
<script>
document.getElementById("q").addEventListener("keydown", e => { if (e.key === "Enter") go(); });
async function go(){
  const q = document.getElementById("q").value;
  const mode = document.getElementById("mode").value;
  const r = await fetch("/search?q=" + encodeURIComponent(q) + "&mode=" + mode);
  const d = await r.json();
  document.getElementById("meta").textContent = d.mode + " | " + d.latency_ms + " ms | " + d.results.length + " results";
  document.getElementById("out").innerHTML = d.results.map(x =>
    '<div class="r"><a href="' + x.url + '" target="_blank">' + x.title + '</a>' +
    ' <span class="m">score ' + x.score + '</span><div>' + x.snippet + '...</div></div>'
  ).join("");
}
</script></body></html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE