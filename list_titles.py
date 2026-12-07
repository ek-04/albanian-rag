from opensearchpy import OpenSearch, helpers

c = OpenSearch(hosts=[{"host": "localhost", "port": 9200}], use_ssl=False)
seen, titles = set(), []
for h in helpers.scan(c, index="sq_docs",
                      query={"_source": ["title"], "query": {"match_all": {}}}):
    t = h["_source"]["title"]
    if t not in seen:
        seen.add(t)
        titles.append(t)

with open("titles.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(titles))
print(len(titles), "articles written to titles.txt")