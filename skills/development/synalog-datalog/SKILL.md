---
name: synalog-datalog
description: Write, explain and test Synalog (Datalog/Logica-family) business rules that compile to SQL, and use or extend the genai-tk Datalog workspace (genai_tk.extra.datalog), its agent tools and notebook. Use when editing rule programs, DatalogWorkspace code, config/datalog.yaml, or Datalog docs and tests.
---

# Synalog Datalog Rules in genai-tk

[Synalog](https://synalinks.github.io/synalog/) is a Datalog-family language, a Rust fork of
[Logica](https://logica.dev/), that compiles named rules to SQL. genai-tk wraps it in a
read-only, draft-versioning workspace: [genai_tk/extra/datalog.py](../../../genai_tk/extra/datalog.py).

**Why it exists:** a schema is not a meaning. Instead of re-deriving "repeat buyer" in every SQL
query, define it **once** as a named rule that other rules reuse. The rule base is text, versioned
like code; every answer traces back through named rules to source tables.

## Mental model: every rule is a view

Explain Synalog by pairing a simple rule with its SQL, then show how composition scales.
Think of a predicate as a table and a rule as a `SELECT` defining it.

| Synalog | SQL |
|---|---|
| `Purchase(invoice_id:, customer_id:) :- invoice(InvoiceId: invoice_id, CustomerId: customer_id);` | `SELECT InvoiceId AS invoice_id, CustomerId AS customer_id FROM invoice` |
| `A(x:), B(x:)` (comma + shared variable) | `JOIN ... ON A.x = B.x` / `AND` |
| `A(x:) \| B(x:)` | `UNION ALL` |
| `~B(x:)` (needs a positive `A(x:)` too) | `NOT EXISTS` |
| `amount > 100`, `country in ["USA", "Canada"]`, `v is null` | `WHERE ...` |
| `t == amount * 1.1` | computed column |
| `Head(k:, total? += amount) distinct :- ...` | `SUM(amount) ... GROUP BY k` |
| `n? += 1`, `m? Max= x`, `Min=`, `Avg=`, `List=`, `Set=`, `best? ArgMax= k -> v` | `COUNT`, `MAX`, ... |
| `size == (if a > 1000 then "large" else "small")` | `CASE WHEN ... END` |
| `@OrderBy(P, "col", "DESC"); @Limit(P, 10);` (before the rule) | `ORDER BY` / `LIMIT` |
| several rules with the same head | union of their rows |

Each predicate a rule depends on compiles to a `WITH` clause, so the program's layering is visible
in the SQL. All forms above verified with synalog 3.0.0 (the pinned version).

## Syntax rules that trip agents

- **Named arguments only**: `Pred(column: variable)`; `Pred(column:)` when names match. Positional
  arguments are rejected by the verifier.
- **Raw tables are lower-case** (`invoice`, `invoiceline`) but keep their **actual column labels**
  (`InvoiceId`). Map them once into PascalCase predicates and build on those.
- **Every statement ends with `;`**; place directives such as `@OrderBy` and `@Limit` before their rule.
- **Aggregation requires `distinct`** after the head; the non-aggregated head columns are the
  `GROUP BY` key. `distinct` also restores set semantics: rules are multisets (like SQL) by default.
- **Head variables must be bound in the body** (verifier error `Unbound variable`).
- **Grain**: `n? += 1` counts rows of the body. Joining invoices with their lines and counting
  yields lines, not invoices. Aggregate per invoice first (`Basket`), then per customer.
- **Money**: use integer cents when the policy compares whole-cent amounts:
  `cents: ToInt64(Round(100 * unit_price)) * quantity`.
- **Dates**: compare as strings, e.g. `ToString(created_at) >= "2024-01-01"`; `Today(date:)` is built in.
- Common built-ins: `Substr`, `Length`, `Upper`, `Lower`, `Like`, `Round`, `Abs`, `Coalesce`,
  `ToInt64`, `ToFloat64`, `ToString`.

## Native Synalog directives

| Directive | Purpose |
|---|---|
| `@OrderBy(Pred, "column", "DESC");` | Sort results. Include a tie-breaker for stable previews. |
| `@Limit(Pred, 10);` | Cap the predicate's result, independently of the preview limit. |
| `@Ground(Pred);` | Force materialization before evaluating dependents, rather than inlining the predicate. This can write to the target database. |
| `@Recursive(Pred, 10);` | Allow recursion with a bounded iteration count. |
| `@Key(Pred, "column");` | Declare which columns uniquely identify a row. |
| `@Engine("psql");` | Set the target SQL engine for a standalone program. |
| `@Assert(Pred, name: "…");` | Declare a contract to check by querying for counterexamples. |

These are native language features, not a workspace allowlist. Workspace drafts and agent
tools accept only `@OrderBy` and `@Limit`. Run assertions through the native API; do not
add materialization, recursive plans, or engine overrides to workspace drafts. See the
[Synalog directive reference](https://synalinks.github.io/synalog/language/directives/).

## Authoring workflow (tables → facts → concepts → policy → contracts)

1. **Schema**: `workspace.schema()` lists tables/views and their columns.
2. **Facts**: one predicate per source table at its natural grain (`Purchase`, `SaleLine`).
3. **Concepts**: reusable aggregates and joins at an explicit grain (`Basket`, `CustomerSales`).
4. **Check the data, not only the code**: query component predicates, compare grains side by side,
   look at distributions (a threshold may filter nobody), and count the full result with an
   aggregate predicate (`SegmentSize(customers? += 1) distinct :- RepeatBuyer(customer_id:);`)
   rather than trusting a truncated preview.
5. **Policy**: a short rule over concepts; no repeated joins.
6. **Contracts** (`@Assert`, developer-side only, see below).
7. **Save** under a fresh name (saves never overwrite); extend by loading and appending rules.

Clarify ambiguous business terms with the user before saving. An instruction that cannot match
any row (for example "0 total") usually means something else was meant: in a double-quoted shell
argument, `$40` expands to `0`. Use single quotes or write "40 dollars".

## genai-tk workspace API

```python
from genai_tk.extra.datalog import get_datalog_workspace

ws = get_datalog_workspace("chinook")          # key under `datalog:` in config/datalog.yaml
ws.schema()                                    # {"Invoice": ["InvoiceId", ...], ...}
compiled = ws.validate(source, "RepeatBuyer")  # offline: .sql, .setup, .warnings
result = ws.query(source, "RepeatBuyer", limit=20)  # .columns, .rows, .truncated, .warnings
ws.save_draft("repeat_buyers_v1", source, "RepeatBuyer")  # previews, then writes <drafts_dir>/<name>.l
ws.load_draft("repeat_buyers_v1"); ws.list_drafts()
```

Configuration ([config/datalog.yaml](../../../config/datalog.yaml)) takes a SQLAlchemy URL;
its dialect selects the Synalog engine (for example, `postgresql` → `psql`):

```yaml
datalog:
  sales:
    backend: synalog
    url: ${oc.env:DATALOG_DATABASE_URL}
    drafts_dir: ${paths.data_root}/datalog/sales   # omit for a read-only toolset
    max_rows: 100
    timeout_seconds: 5
```

Invariants to preserve when changing the module:

- **Read-only, per dialect**: each query uses a fresh connection with read-only and timeout
  safeguards. Reject dialects where those safeguards are unavailable. The upstream tutorials
  cover native engines and features beyond what the workspace supports.
- **Bounded drafts**: self-contained programs only (`import` is rejected before parsing), only
  `@OrderBy`/`@Limit` directives, one SQL statement plus optional engine setup statements,
  `limit + 1` rows fetched to report truncation.
- **No paths or SQL from agents**: tools bind a workspace key; draft names match
  `[A-Za-z][A-Za-z0-9_]{0,63}`; saves never overwrite; symlinked drafts are refused.
- A new rule language implements `RuleCompiler.compile(source, predicate, limit, dialect)`.

Agent tools: [datalog_tools.py](../../../genai_tk/agents/tools/langchain/datalog_tools.py)
(`datalog_schema`, `datalog_validate`, `datalog_query`, plus draft tools when `drafts_dir` is set).
Runtime agent workflow: [datalog-business-rules](../../runtime/datalog-business-rules/SKILL.md).
Example profile: [config/examples/agents/datalog.yaml](../../../config/examples/agents/datalog.yaml).

## Assertions (`@Assert`): contracts in a second notation

A rule says *how*; an assertion says *what the rows must satisfy*, as a first-order statement in
Lean-like syntax. Predicates take columns **by position** there: `RepeatBuyer c n s` means "this
row exists". Synalog compiles each statement into a **counterexample query**: no rows means the
contract holds on this data (a test, not a proof).

```text
@Assert(RepeatBuyer,
  definition: "∀ c n s, RepeatBuyer c n s → n >= 2 ∧ s >= 4000",
  key: "∀ c n s m t, RepeatBuyer c n s → RepeatBuyer c m t → n = m ∧ s = t");
```

| Kind | Statement shape | Catches |
|---|---|---|
| key | `∀ c r s, P c r → P c s → r = s` | duplicating join, missing `distinct` |
| reference | `∀ c r, P c r → ∃ k, Customer c k` | orphan rows |
| bound | `∀ c, 0 ≤ Share c ∧ Share c ≤ 1` | wrong denominator |
| total | `∑ c, Share c = 1` | rows lost or double-counted |

ASCII spellings exist (`forall`, `exists`, `->`, `/\`, `not`). Run them with the native API and
execute the SQL on a read-only connection (the workspace and tools deliberately reject `@Assert`):

```python
# engine is the Synalog engine name for the target database, e.g. "psql".
for a in synalog.assertions(program, engine=engine):
    sql = synalog.counterexamples(program, a["predicate"], a["name"], engine=engine)
```

Present results like `synalog verify`: `✓ holds` / `✗ violated (N counterexamples)` plus the
counterexample rows, explaining which positional variable maps to which column.

## Teaching and documenting

Show each rule with its result as a table. Use names or titles in the displayed results, but
keep IDs as join and grouping keys. Show generated SQL (`ws.validate(...).sql`) for a simple
first rule and a composed final rule, as in the
[Chinook notebook](../../../notebooks/chinook_datalog.ipynb). Prefer data checks written as
rules (grain comparison, distributions, counts) over hand-written SQL comparisons.

## Testing

Integration tests live in [tests/integration_tests/test_datalog.py](../../../tests/integration_tests/test_datalog.py)
(marker `requires_feature("datalog")`):

```bash
uv run --extra datalog pytest tests/integration_tests/test_datalog.py -q
```

Point `DatalogConfig(url=...)` at an isolated test database.

## References

- [Synalog documentation](https://synalinks.github.io/synalog/) and its
  [assertions guide](https://synalinks.github.io/synalog/assertions/).
- [Logica: from facts to functors](https://github.com/EvgSkv/logica/blob/main/docs/learn/logica.md)
  for the language's logic-programming foundations.
- [Logica DuckDB tutorial notebook](https://github.com/EvgSkv/logica/blob/main/tutorial/Logica_DuckDB_tutorial.ipynb)
  for examples of explaining rules alongside their results.
- [GenAI Toolkit Datalog guide](../../../docs/datalog.md) for workspace configuration and limits.
