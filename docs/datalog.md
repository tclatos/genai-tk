# Executable Datalog Business Rules

Use the optional `datalog` extra to turn recurring business definitions into
executable, versioned rule drafts. A draft names facts, concepts, and policies
once, then runs the same definitions over current data whenever needed. For
example, define *purchase* at invoice grain, use it to count purchases per
customer, and reuse the result when qualifying customers for a loyalty tier.
The [Chinook notebook](../notebooks/chinook_datalog.ipynb) walks through
this progression and checks the full segment against an independent invoice total.
It also demonstrates Synalog's native `@Assert` API: compile counterexample
queries, confirm an eligibility contract, and inspect witnesses for a deliberately
false assumption. These standalone checks are separate from workspace drafts;
the workspace does not execute assertion directives.

## Install and try

From the toolkit checkout:

```bash
uv sync --extra datalog --inexact
uv run --extra datalog cli agents run chinook-datalog \
  'Define repeat buyers as customers with at least two invoices and $40 total. Preview the segment and save repeat_buyers_v1.'
```

The agent needs a configured LLM; the notebook and Python API do not. In an
application using the toolkit as a dependency, install `genai-tk[datalog]`.
Synalog is pinned to the tested 3.0.0 API. The bundled demo uses the repository's
[Chinook fixture](../tests/data/Chinook.sqlite); configure your own database in
other applications.

## Configure a workspace

Add a YAML file under your application's normal config merge patterns. Workspace
keys select a compiler, a SQLite file and optionally a directory for saved drafts:

```yaml
datalog:
  sales:
    backend: synalog
    database: ${paths.data_root}/sales.sqlite
    drafts_dir: ${paths.data_root}/datalog/sales
    max_rows: 100
    timeout_seconds: 5
```

Existing OmegaConf interpolation and `:profiles:` overlays apply. For instance,
you can point `datalog.sales.database` at a test snapshot and direct
`datalog.sales.drafts_dir` to a separate directory under a test profile.
Use absolute or interpolated project paths so workspace locations are explicit.
Omit `drafts_dir` to expose only schema, validation and query tools.

## Author and reuse a draft in Python

```python
from genai_tk.extra.datalog import get_datalog_workspace

workspace = get_datalog_workspace("chinook")
source = """
Purchase(invoice_id:, customer_id:) :-
  invoice(InvoiceId: invoice_id, CustomerId: customer_id);
InvoiceCount(customer_id:, invoices? += 1) distinct :- Purchase(customer_id:);
RepeatBuyer(customer_id:, invoices:) :-
  InvoiceCount(customer_id:, invoices:), invoices >= 2;
@OrderBy(RepeatBuyer, "customer_id");
"""

compiled = workspace.validate(source, "RepeatBuyer")  # Offline: SQL and warnings
preview = workspace.query(source, "RepeatBuyer", limit=5)
print(preview.columns, preview.rows, preview.truncated)

# After checking that the draft expresses the intended policy:
workspace.save_draft("repeat_buyers_v1", source, "RepeatBuyer")

# In a later process/session:
workspace = get_datalog_workspace("chinook")
source = workspace.load_draft("repeat_buyers_v1")
print(workspace.query(source, "RepeatBuyer", limit=5))
```

Validation checks the structure and compiles the chosen predicate; it does not
verify that the SQLite columns exist or that the definition matches your policy.
A query executes against the configured database. It returns column names,
positional rows, a truncation flag and compiler warnings. Use `@OrderBy` with
tie-breakers for repeatable previews. A save previews the selected predicate and
writes the complete program as a `.l` file under a fresh name; it never
overwrites a previous version. Saving is not approval, and no draft is loaded or
promoted automatically. Test important predicates and review a source diff
before approving one.

## Add the tools and skill to an agent

In an agent profile, use the tool factory with a fixed workspace key. For
DeepAgents, load the runtime skills as shown in the
[bundled example profile](../config/examples/agents/datalog.yaml). The
[Datalog business rules skill](../skills/runtime/datalog-business-rules/SKILL.md) teaches
the schema → facts → concepts → policy → verification workflow. The bundled
profile restricts generic file access to reading that skill; use the Datalog
tools, not generic file tools, to manage drafts.

```yaml
agents:
  sales-datalog:
    harness: langchain
    type: deep
    skill_directories:
      - package:genai_tk/skills/runtime
    tools:
      - genai_tk.agents.tools.langchain.datalog_tools.create_datalog_tools:
          workspace: sales
```

The tools are `datalog_schema`, `datalog_validate`, and `datalog_query`.
A configured draft directory adds `datalog_list_drafts`, `datalog_load_draft`,
and `datalog_save_draft`. An agent can list or load a prior draft, extend the
complete program, test it, and save it under a new name. The tools do not accept
database paths, draft paths or raw SQL.

## Architecture and limits

The Python workspace manages configuration, named drafts, read-only SQLite
execution and results independently of the rule language. A `RuleCompiler`
implements the narrow source/predicate/limit → SQL and warnings contract.
Synalog is the only registered backend today. A future Logica adapter could use
the same workspace and tools, but would need its own syntax, capabilities and
compatibility tests; existing Synalog drafts are not promised to be portable.

The first release accepts self-contained Synalog programs that yield one SQLite
query. The word `import` is reserved. Only `@OrderBy` and `@Limit` directives
are accepted; there is no materialization, recursive execution plan, assertion
directive execution, or remote database support. Query rows and SQLite execution
time are bounded; that time limit is not a compiler or memory sandbox. Use
dedicated, trusted data sources and draft directories. Anyone with workspace
access can query the configured database's data; this is not row-level access
control or a boundary between untrusted tenants.
