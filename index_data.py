from datasets import load_dataset
from opensearchpy import OpenSearch, helpers
from sentence_transformers import SentenceTransformer

INDEX = "sq_docs"
N_ARTICLES = 500   # small first test; we raise it later

# Albanian stop words, already written without diacritics
# (asciifolding runs before the stop filter)
SQ_STOP = [
    "dhe", "e", "te", "i", "ne", "nje", "me", "per", "qe", "nga", "eshte",
    "ishte", "si", "por", "ose", "u", "do", "se", "kjo", "ky", "kete",
    "keto", "ato", "ai", "ajo", "ata", "une", "ti", "ju", "jane", "ka",
    "kane", "pas", "para", "mbi", "nen", "deri", "edhe", "po", "jo", "pa",
    "sipas", "pra", "ka", "mund", "duke", "ishin", "kishte"
]

client = OpenSearch(hosts=[{"host": "localhost", "port": 9200}], use_ssl=False)
model = SentenceTransformer("intfloat/multilingual-e5-small")  # 384 dims, supports Albanian

if client.indices.exists(index=INDEX):
    client.indices.delete(index=INDEX)

client.indices.create(index=INDEX, body={
    "settings": {
        "index": {"knn": True},
        "analysis": {
            "filter": {
                "sq_stop": {"type": "stop", "stopwords": SQ_STOP}
            },
            "analyzer": {
                "albanian_custom": {
                    "type": "custom",
                    "tokenizer": "standard",
                    "filter": ["lowercase", "asciifolding", "sq_stop"]
                }
            }
        }
    },
    "mappings": {"properties": {
        "title": {"type": "text", "analyzer": "albanian_custom"},
        "text": {"type": "text", "analyzer": "albanian_custom"},
        "url": {"type": "keyword"},
        "source": {"type": "keyword"},
        "embedding": {"type": "knn_vector", "dimension": 384,
                      "method": {"name": "hnsw", "space_type": "cosinesimil",
                                 "engine": "lucene"}},
    }},
})

def chunks(text, size=700):
    paras = [p.strip() for p in text.split("\n") if len(p.strip()) > 80]
    buf = ""
    for p in paras:
        if len(buf) + len(p) > size and buf:
            yield buf
            buf = p
        else:
            buf = (buf + " " + p).strip()
    if buf:
        yield buf

def flush(batch):
    vecs = model.encode(["passage: " + b["text"] for b in batch],
                        normalize_embeddings=True, batch_size=32)
    actions = [{"_index": INDEX, "_source": {**b, "embedding": v.tolist()}}
               for b, v in zip(batch, vecs)]
    helpers.bulk(client, actions)

ds = load_dataset("wikimedia/wikipedia", "20231101.sq", split="train", streaming=True)

batch, n_docs = [], 0
for i, art in enumerate(ds):
    if i >= N_ARTICLES:
        break
    for c in chunks(art["text"]):
        batch.append({"title": art["title"], "text": c,
                      "url": art["url"], "source": "wikipedia"})
        n_docs += 1
        if len(batch) >= 64:
            flush(batch)
            batch = []
            print("indexed chunks so far:", n_docs, flush=True)
if batch:
    flush(batch)
client.indices.refresh(index=INDEX)
print("DONE. indexed chunks:", n_docs)