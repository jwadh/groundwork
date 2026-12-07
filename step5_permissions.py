"""Step 5: permissions and declining when unsure.

    python step5_permissions.py                          # run the examples
    python step5_permissions.py bob "your question"      # ask as a specific user
"""
import sys

from assistant.answer import Assistant
from assistant.chunking import chunk_all
from assistant.documents import load_documents
from assistant.permissions import load_users
from assistant.search import SearchIndex

assistant = Assistant(SearchIndex(chunk_all(load_documents())))
users = load_users()
print(f"LLM: {assistant.llm.describe()}   Decline threshold: {assistant.min_similarity}\n")

EXAMPLES = [
    # (user, question, what to look for)
    ("bob",   "how much commission do sales reps earn", "Store associate: must NOT see the HR comp plan."),
    ("alice", "how much commission do sales reps earn", "Sales rep: also has no 'hr' space. The plan says not to share with reps."),
    ("hana",  "how much commission do sales reps earn", "HR partner: allowed. Should get the real answer."),
    ("bob",   "what discount can I approve in EMEA",    "The discount policy is in the 'sales' space. Bob can't see it."),
    ("alice", "what discount can I approve in EMEA",    "Alice is in sales: should answer, with the EMEA 15% rule."),
    ("bob",   "what's the weather in Denver tomorrow",  "Off-topic: should decline BEFORE calling the LLM (low score)."),
    ("mallory", "what is the return policy",            "Unknown user: gets nothing. Fail closed."),
]

if len(sys.argv) > 2:
    EXAMPLES = [(sys.argv[1], " ".join(sys.argv[2:]), "")]

for user, question, look_for in EXAMPLES:
    a = assistant.ask(question, user=user)
    role = users.get(user, {}).get("role", "unknown user")
    print("=" * 78)
    print(f"{user} ({role}) asks: {question}")
    if look_for:
        print(f"   Look for: {look_for}")
    print(f"\nA: {a.text}")
    if a.declined:
        print(f"   [declined before calling the LLM: {a.reason}]")
    else:
        print(f"   [best match score: {a.top_score:.2f}]")
        for c in a.citations():
            print(f"   {c}")
    print()
