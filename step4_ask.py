"""Step 4: ask questions and get answers with citations.

    python step4_ask.py                         # run the example questions
    python step4_ask.py "your question"         # ask your own
    python step4_ask.py "your question" --show  # also print the sources sent to the LLM
"""
import sys

from assistant.answer import Assistant
from assistant.chunking import chunk_all
from assistant.documents import load_documents
from assistant.search import SearchIndex

assistant = Assistant(SearchIndex(chunk_all(load_documents())))
print(f"LLM: {assistant.llm.describe()}\n")

EXAMPLES = [
    ("can I return a jacket I already wore",
     "Search ranked 'Standard returns' first. Does the answer still say store credit only?"),
    ("can a business customer return something after 30 days",
     "Rule vs. exception: B2B customers follow their contract."),
    ("how heavy is the summit tent and is there any known problem with it",
     "Two-part question: needs the Specifications AND Known issue sections."),
    ("who is the CEO of Trailhead Outfitters",
     "Not in any document. It should say it couldn't find it, not guess."),
]

args = [a for a in sys.argv[1:] if a != "--show"]
show_sources = "--show" in sys.argv
questions = [(" ".join(args), "")] if args else EXAMPLES

for question, look_for in questions:
    a = assistant.ask(question)
    print("=" * 78)
    print(f"Q: {question}")
    if look_for:
        print(f"   Look for: {look_for}")
    print(f"\nA: {a.text}\n")
    print("Cited:", *(a.citations() or ["(nothing cited)"]), sep="\n   ")
    if show_sources:
        print("\nAll sources sent to the LLM:")
        for i, c in enumerate(a.sources, start=1):
            print(f"   [{i}] {c.chunk_id}  ({c.title} > {c.heading})")
print()
