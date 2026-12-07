"""Step 3: compare keyword, meaning and hybrid search.

    python step3_search.py                       # run the example questions
    python step3_search.py "your own question"   # try any question
"""
import sys

from assistant.chunking import chunk_all
from assistant.documents import load_documents
from assistant.search import SearchIndex

print("Building the search index (first run downloads a ~70 MB model)...")
index = SearchIndex(chunk_all(load_documents()))
print(f"Indexed {len(index.chunks)} chunks. Meaning search uses: {index.embedder.name}\n")

EXAMPLES = [
    ("how heavy is the tent",
     "'heavy' isn't in any document. Meaning search should find 'Packed weight'."),
    ("TENT-SUM-2P",
     "An exact product code. Keyword search should nail it."),
    ("can I return a jacket I already wore",
     "No shared words with 'Used or damaged items'. Needs meaning search."),
    ("EMEA discount above 15%",
     "Both methods should agree on the discount policy."),
]


def show(label, results):
    print(f"  {label}")
    for rank, (chunk, score) in enumerate(results[:3], start=1):
        print(f"    {rank}. {chunk.chunk_id:28} {chunk.heading[:30]:30}  score={score}")


questions = [(" ".join(sys.argv[1:]), "Your question.")] if len(sys.argv) > 1 else EXAMPLES
for question, what_to_look_for in questions:
    print("=" * 78)
    print(f'Q: "{question}"')
    print(f"   Look for: {what_to_look_for}")
    show("KEYWORD (BM25):", index.keyword(question))
    show("MEANING (embeddings):", index.semantic(question))
    show("HYBRID (both, fused with RRF):", index.hybrid(question))
print()
