"""Step 2: compare naive vs. structure-aware chunking.

    python step2_chunking.py
"""
from assistant.chunking import chunk_all, chunk_by_section, chunk_fixed
from assistant.documents import load_documents

docs = {d.doc_id: d for d in load_documents()}


def show(chunk, limit=400):
    text = chunk.text if len(chunk.text) <= limit else chunk.text[:limit] + " ..."
    print(f"  --- {chunk.chunk_id}  [space={chunk.space}]  ({chunk.words()} words)")
    print("  " + text.replace("\n", "\n  "))


print("=" * 70)
print("1) Totals")
for strategy in ("fixed", "section"):
    chunks = chunk_all(list(docs.values()), strategy)
    avg = sum(c.words() for c in chunks) / len(chunks)
    print(f"   {strategy:8}: {len(chunks):3} chunks, average {avg:.0f} words")

print("\n" + "=" * 70)
print("2) The tent spec table, cut the NAIVE way (every 40 words)")
print("   Watch the table get split between chunks:")
for c in chunk_fixed(docs["summit-tent-spec"], size=40, overlap=10)[:3]:
    show(c)

print("\n" + "=" * 70)
print("3) The same document, cut BY SECTION")
for c in chunk_by_section(docs["summit-tent-spec"]):
    show(c)

print("\n" + "=" * 70)
print("4) Why the 'Title > Heading' prefix matters")
c = [c for c in chunk_by_section(docs["return-policy"]) if c.heading == "Business customers"][0]
show(c)
print("  Without the first line, this chunk wouldn't say WHICH policy it's about.")

print("\n" + "=" * 70)
print("5) Permissions travel with every chunk")
for space in ("company", "sales", "hr"):
    n = sum(1 for c in chunk_all(list(docs.values())) if c.space == space)
    print(f"   space={space:8} {n} chunks")
print("   Step 5 will filter on this, so bob can never retrieve an 'hr' chunk.\n")
