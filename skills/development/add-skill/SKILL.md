---
name: add-skill
description: How to create a new SKILL.md for a genai-tk project — format, conventions, and wiring to agent profiles.
tags: [skills, agents, documentation]
version: "1.0"
---

# Create a New Skill

Skills are SKILL.md files that give agents **procedural knowledge on demand**.
They are loaded progressively — agents read them when needed, not on every call.

## Quick Method (CLI)

```bash
cli skills create my-skill-name
# Then edit: skills/custom/my-skill-name/SKILL.md
```

## Manual Method

### Step 1: Create the directory

```bash
mkdir -p skills/custom/my-skill-name
```

### Step 2: Create SKILL.md

```markdown
---
name: my-skill-name
description: One sentence — what this skill enables an agent to do.
tags: [tag1, tag2]
version: "1.0"
author: ""
---

# My Skill Name

## When to Use

Describe exactly when an agent should apply this skill. Be specific:
"Use this skill when the user asks to query the knowledge graph with Cypher."

## Workflow

1. First action — be imperative, not passive
2. Second action — include concrete examples (selectors, commands, URLs)
3. Third action — describe expected outcomes

## Code Map

| Concern | Path |
|---------|------|
| Main logic | `<package>/...` |
| Config | `config/...` |
| Tests | `tests/...` |

## Examples

```bash
# Concrete CLI example
cli agents run my_agent "use my-skill to do X"
```

## References

- Related skill: `skills/custom/related-skill/SKILL.md`
- genai-tk docs: `docs/EXTENDING.md`
```

### Step 3: Validate

```bash
cli skills validate my-skill-name
```

`cli skills list` and `cli skills validate --all` also discover explicit
additional roots from top-level `skills.directories` in the merged config.
Each configured root contains skill directories directly; entries may use
`${paths.*}` references or `package:<distribution>/<subpath>`. The toolkit only
walks the roots named in this setting.

```yaml
skills:
  directories:
    - ${paths.project}/../my_package/skills
    - package:my_package/agent/skills
```

### Step 4: Wire to an agent profile

**Important:** skills are only honored at runtime by `harness: langchain,
type: deep` profiles and by any `harness: deerflow` profile — deepagents'
`SkillsMiddleware` reads and injects skill content for `type: deep`, and
DeerFlow's own runtime (`genai_tk/agents/deer_flow/config_bridge.py`) loads
`skills`/`skill_directories` independently, regardless of `mode`. A
`harness: langchain, type: react` (or `custom`) profile parses
`skill_directories` without error but never loads the skill into the model's
context — see `skills/genai-tk/agent-profiles/SKILL.md` for the full
comparison. If your skill must be available to the running agent (not just
to a human/Copilot developer), pick one of:

```yaml
# LangChain deep agent
agents:
  my_agent:
    harness: langchain
    type: deep
    skill_directories:
      - package:genai_tk/skills/runtime
      - ${paths.project}/skills/custom

# DeerFlow agent (any mode)
agents:
  my_deerflow_agent:
    harness: deerflow
    mode: pro
    skills:
      - my-skill-name
    skill_directories:
      - ${paths.project}/skills/custom
```

Package sources follow the installed package version; editable installs follow
the checkout. DeerFlow package skill visibility needs further integration work.
Use `cli skills sync` when an external editor needs project-local copies.

## Format Rules (skills.sh compatible)

- **Frontmatter** (YAML between `---`) must have `name` and `description`
- **`## When to Use`** — tells the agent when to load this skill
- **`## Workflow`** — numbered steps, imperative voice
- **`## Code Map`** — table of paths the agent needs to navigate
- Keep total length under **300 lines** — shorter skills are loaded more reliably
- **No passive voice** — "Navigate to X", not "X should be navigated to"

## Sharing Your Skill

To share publicly via skills.sh:
1. Push to a GitHub repo as `<repo>/<skill-name>/SKILL.md`
2. Others install with: `cli skills add --skillssh your-org/your-repo`, or declare it in their
   project `skills.yaml` (`sources: - git: <repo-url>` with `path:` / `ref:`) and run `cli skills sync`
3. Optionally register at https://www.skills.sh

## Code Map

| Concern | Path |
|---------|------|
| Skill discovery | `genai_tk/main/skills_manager.py` |
| Skill validation | `genai_tk/main/skills_manager.py::validate_skill` |
| Skills CLI | `genai_tk/cli/commands_skills.py` |
| Bundled skills | `skills/genai-tk/`, `skills/copilot/` |
