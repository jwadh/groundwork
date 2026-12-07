# Groundwork

**An AI assistant that answers from your documents and your data: grounded, permission-aware, and measured with evals.** Built step by step as a learning project.

It's an AI assistant for a fictional outdoor-gear company, **Trailhead Outfitters**,
that answers questions from **documents** (V1), **sales data** (V2), and understands the
company's **business language** (V3), with evals at every stage.

## Setup (once)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then add your API key
python scripts/build_warehouse.py
python step1_check.py
```

## The roadmap

| Step | You build | What you learn | Version |
|---|---|---|---|
| **1** | Project, sample data, LLM connection | What the assistant has to work with | Setup |
| 2 | Load and chunk documents | Why chunking decides answer quality | V1 |
| 3 | Search: keyword + vector (hybrid) | How retrieval finds the right passage | V1 |
| 4 | Answers with citations | Grounding: answer only from sources | V1 |
| 5 | Permissions + declining when unsure | Trust: never leak, never guess | V1 |
| 6 | Golden set + eval harness + LLM judge | Measuring quality, not guessing | V1 |
| 7 | Data questions: the LLM plans, SQL calculates | "The LLM never does the math" | V2 |
| 8 | Router for mixed questions | Combining numbers + documents | V2 |
| 9 | Semantic layer: descriptions, synonyms, glossary | Why context beats a bigger model | V3 |
| 10 | Feedback loop + simple UI | Running it like a real product | Ops |

## What's in the sample data (Step 1)

**Documents** (`data/docs/`), each with a permission **space**:
- `company`: return policy, product specs, travel policy, fiscal calendar and revenue definitions
- `sales`: discount approval policy
- `hr`: confidential sales compensation plan

**Users** (`data/users.json`): alice (sales), bob (store, company docs only), hana (HR, everything).

**Sales warehouse** (`data/warehouse.db`, SQLite). Tables `fct_ord`, `dim_prd`, `dim_rgn`.
The column names are cryptic on purpose (`rev_rec_dt`, `dsc_pct`, `rtn_flg`), like real warehouses.

**Traps planted for later steps:**
1. **Two kinds of revenue:** gross vs. net give different numbers (Step 7).
2. **Fiscal calendar:** the fiscal year starts Feb 1, so "Q3" means Aug–Oct, not Jul–Sep (Steps 7, 9).
3. **A hidden story:** EMEA discounts jump to ~22% in fiscal Q3 FY2026 (vs ~6% before),
   which the discount policy explains. A great assistant connects both (Step 8).
4. **A confidential doc** that bob must never see (Step 5).
