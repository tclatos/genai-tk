"""Core logic for skill discovery, validation, installation, and creation."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import yaml
from loguru import logger

from genai_tk.main.models_skills import SkillInfo, SkillManifest

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MANIFEST_FILENAME = "skills.yaml"

# Bundled skill roots shipped with genai-tk (relative to project root or
# resolved via genai_tk package path).
_BUNDLED_ROOTS_NAMES = ["langchain_examples", "public"]

# Map directory names to skill categories shown in `cli skills list`.
# Directories not in this map fall back to "custom".
_DIR_CATEGORY: dict[str, str] = {
    "runtime": "runtime",
    "development": "development",
    "governance": "governance",
    "vendor": "vendor",
    "custom": "custom",
    "community": "custom",
    # Legacy fallbacks
    "genai-tk": "development",
    "genai-graph": "development",
    "copilot": "development",
    "public": "runtime",
    "langchain_examples": "runtime",
}

SKILL_FRONTMATTER_REQUIRED = {"name", "description"}

SKILL_TEMPLATE = """\
---
name: {name}
description: {description}
tags: {tags}
version: "1.0"
author: ""
---

# {title}

## When to Use

{when_to_use}

## Workflow

1. Step one...
2. Step two...
3. Step three...

## Code Map

| Concern | Path |
|---------|------|
| Main logic | `<package>/...` |

## References

- [genai-tk docs](https://github.com/tclatos/genai-tk)
"""


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def parse_frontmatter(path: Path) -> dict:
    """Parse YAML frontmatter from a SKILL.md file."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    match = re.match(r"^---\n(.*?)\n---\n", text, flags=re.DOTALL)
    if not match:
        return {}
    try:
        return yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        return {}


def discover_skills(roots: list[Path], source: str = "custom", category: str = "custom") -> list[SkillInfo]:
    """Walk *roots* and return a SkillInfo for every SKILL.md found one level deep.

    Expected layout: <root>/<skill-name>/SKILL.md
    """
    skills: list[SkillInfo] = []
    for root in roots:
        if not root.is_dir():
            continue
        for skill_dir in sorted(root.iterdir()):
            if not skill_dir.is_dir():
                continue
            skill_file = skill_dir / "SKILL.md"
            if not skill_file.exists():
                continue
            fm = parse_frontmatter(skill_file)
            skill_cat = fm.get("category") or category
            skill_src = fm.get("source") or source
            skills.append(
                SkillInfo(
                    name=fm.get("name", skill_dir.name),
                    description=fm.get("description", ""),
                    path=skill_dir,
                    source=skill_src,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]  # paired: mypy ignores this line too
                    category=skill_cat,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]  # paired: mypy ignores this line too
                    tags=fm.get("tags") or [],
                    version=str(fm.get("version", "")),
                    author=str(fm.get("author", "")),
                )
            )
    return skills


def _configured_skill_roots(project_dir: Path) -> list[Path]:
    """Resolve explicitly configured skill roots without walking package trees."""
    from genai_tk.agents.skill_sources import resolve_skill_sources
    from genai_tk.config_mgmt.config_mngr import global_config, paths_config
    from genai_tk.config_mgmt.file_patterns import resolve_config_path

    try:
        entries = global_config().get_list("skills.directories", default=[], value_type=str)
        project_root = paths_config().project
    except Exception as exc:
        logger.debug("Could not read configured skill roots: {}", exc)
        return []

    roots: list[Path] = []
    for entry in resolve_skill_sources(entries):
        resolved = Path(resolve_config_path(entry)).expanduser()
        if not resolved.is_absolute():
            resolved = project_root / resolved
        roots.append(resolved.resolve())
    return list(dict.fromkeys(roots))


def discover_all_skills(project_dir: Path, additional_roots: list[Path] | None = None) -> list[SkillInfo]:
    """Discover bundled, project-local, and explicitly configured skills."""
    from importlib.resources import files as pkg_files

    skills_by_name: dict[str, SkillInfo] = {}

    # 1. Bundled skills shipped inside genai_tk package
    try:
        bundled_root = Path(str(pkg_files("genai_tk") / "skills"))
        if bundled_root.is_dir():
            for sub in sorted(bundled_root.iterdir()):
                if sub.is_dir():
                    cat = _DIR_CATEGORY.get(sub.name, sub.name)
                    src = "vendor" if sub.name == "vendor" else "bundled"
                    for s in discover_skills([sub], source=src, category=cat):
                        skills_by_name[s.name] = s
    except Exception as exc:
        logger.debug("Could not locate bundled skills: {}", exc)

    # 2. Project-local skills (runtime, development, governance, vendor, custom, community, genai-tk, genai-graph)
    local_skills_root = project_dir / "skills"
    if local_skills_root.is_dir():
        for sub in sorted(local_skills_root.iterdir()):
            if not sub.is_dir():
                continue
            cat = _DIR_CATEGORY.get(sub.name, sub.name)
            if sub.name == "community":
                src = "skillssh"
            elif sub.name == "vendor":
                src = "vendor"
            elif sub.name == "custom":
                src = "custom"
            else:
                src = "bundled"
            for s in discover_skills([sub], source=src, category=cat):
                # Local skills take precedence / overwrite bundled entries
                skills_by_name[s.name] = s

    # 3. Explicit roots support colocated package skills without scanning arbitrary packages.
    configured_roots = additional_roots if additional_roots is not None else _configured_skill_roots(project_dir)
    for skill in discover_skills(configured_roots, source="custom", category="custom"):
        skills_by_name[skill.name] = skill

    skills = list(skills_by_name.values())

    # 4. Manifest-tracked git/skillssh skills fill in the rest (already covered above,
    #    but we enrich with git_ref from the manifest).
    manifest = load_manifest(project_dir)
    for entry in manifest.skills:
        for s in skills:
            if s.name == entry.name and entry.git_ref:
                s.git_ref = entry.git_ref
                s.repo = entry.repo

    return skills


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_skill(path: Path) -> list[str]:
    """Return a list of validation error strings (empty = valid)."""
    errors: list[str] = []
    skill_file = path / "SKILL.md" if path.is_dir() else path
    if not skill_file.exists():
        return [f"SKILL.md not found in {path}"]

    fm = parse_frontmatter(skill_file)
    for field in SKILL_FRONTMATTER_REQUIRED:
        if not fm.get(field):
            errors.append(f"Missing required frontmatter field: '{field}'")

    text = skill_file.read_text(encoding="utf-8")
    body = re.sub(r"^---\n.*?\n---\n", "", text, flags=re.DOTALL).strip()
    if not body:
        errors.append("SKILL.md body is empty (no content after frontmatter)")

    headings = [line for line in body.splitlines() if line.startswith("#")]
    if not headings:
        errors.append("SKILL.md has no headings — add at least one `## Section`")

    return errors


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def load_manifest(project_dir: Path) -> SkillManifest:
    manifest_path = project_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        return SkillManifest()
    try:
        raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        skills_raw = raw.get("skills", [])
        skills = []
        for item in skills_raw:
            if isinstance(item, dict):
                skills.append(SkillInfo(**item))
        return SkillManifest(skills=skills)
    except Exception as exc:
        logger.warning("Could not parse {}: {}", manifest_path, exc)
        return SkillManifest()


def save_manifest(project_dir: Path, manifest: SkillManifest) -> None:
    manifest_path = project_dir / MANIFEST_FILENAME
    data = {
        "skills": [{k: v for k, v in s.model_dump().items() if v not in (None, "", [], {})} for s in manifest.skills]
    }
    # Convert Path objects to strings for YAML
    for entry in data["skills"]:
        if "path" in entry:
            entry["path"] = str(entry["path"])
    manifest_path.write_text(yaml.dump(data, default_flow_style=False, sort_keys=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------


def install_from_bundled(name: str, dest_root: Path) -> SkillInfo:
    """Copy a bundled genai-tk skill into dest_root/<name>/."""
    from importlib.resources import files as pkg_files

    bundled_root = Path(str(pkg_files("genai_tk") / "skills"))
    # Search all sub-dirs of bundled root for a matching skill
    matches: list[Path] = []
    for sub in bundled_root.rglob("SKILL.md"):
        skill_dir = sub.parent
        fm = parse_frontmatter(sub)
        skill_name = fm.get("name", skill_dir.name)
        if skill_name == name or skill_dir.name == name:
            matches.append(skill_dir)

    if not matches:
        raise ValueError(f"Bundled skill {name!r} not found. Run `cli skills search {name}` to find it.")

    src = matches[0]
    dest = dest_root / name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(str(src), str(dest))

    fm = parse_frontmatter(dest / "SKILL.md")
    return SkillInfo(
        name=fm.get("name", name),
        description=fm.get("description", ""),
        path=dest,
        source="bundled",
        tags=fm.get("tags") or [],
        version=str(fm.get("version", "")),
    )


def install_from_git(repo_url: str, dest_root: Path, ref: str = "", subpath: str = "") -> SkillInfo:
    """Shallow-clone a git repo and extract a skill into dest_root/."""
    import tempfile

    skill_name = Path(subpath).name if subpath else Path(repo_url.rstrip("/")).stem
    dest = dest_root / skill_name

    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["git", "clone", "--depth", "1"]
        if ref:
            cmd += ["--branch", ref]
        cmd += [repo_url, tmp]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"git clone failed: {result.stderr.strip()}")

        src = Path(tmp) / subpath if subpath else Path(tmp)

        # Find SKILL.md — could be at src/ or src/<skill-name>/
        if (src / "SKILL.md").exists():
            actual_src = src
        else:
            candidates = list(src.rglob("SKILL.md"))
            if not candidates:
                raise ValueError(f"No SKILL.md found in {repo_url} (subpath: {subpath or '/'})")
            actual_src = candidates[0].parent

        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(str(actual_src), str(dest))

        # Get the actual commit SHA
        sha_result = subprocess.run(["git", "-C", tmp, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        git_sha = sha_result.stdout.strip() if sha_result.returncode == 0 else ""

    fm = parse_frontmatter(dest / "SKILL.md")
    return SkillInfo(
        name=fm.get("name", skill_name),
        description=fm.get("description", ""),
        path=dest,
        source="git",
        tags=fm.get("tags") or [],
        version=str(fm.get("version", "")),
        repo=repo_url,
        git_ref=git_sha,
    )


def install_from_skillssh(owner_repo: str, dest_root: Path) -> list[SkillInfo]:
    """Install skills via `npx skills add <owner/repo>` and import the results.

    skills.sh CLI installs into the agent-specific config directory (e.g.,
    .cursor/rules/ for Cursor). We run it, then locate and copy any resulting
    SKILL.md files into dest_root/community/.
    """
    import tempfile

    # Check npx is available
    if not shutil.which("npx"):
        raise RuntimeError(
            "npx is not installed. Install Node.js to use skills.sh integration.\n  https://nodejs.org/en/download"
        )

    community_dir = dest_root / "community"
    community_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        # Run without capturing output so interactive prompts (e.g. agent
        # selection) reach the terminal and the user can respond normally.
        result = subprocess.run(
            ["npx", "--yes", "skills", "add", owner_repo],
            cwd=tmp,
            env={**__import__("os").environ, "DISABLE_TELEMETRY": "1"},
        )
        if result.returncode != 0:
            raise RuntimeError(f"npx skills add failed (exit {result.returncode})")

        # Find any markdown files that look like skill files (have YAML frontmatter)
        installed: list[SkillInfo] = []
        for md_file in sorted(Path(tmp).rglob("*.md")):
            fm = parse_frontmatter(md_file)
            if not fm.get("name"):
                continue
            skill_name = fm.get("name", md_file.stem)
            dest = community_dir / skill_name
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(md_file), str(dest / "SKILL.md"))
            installed.append(
                SkillInfo(
                    name=skill_name,
                    description=fm.get("description", ""),
                    path=dest,
                    source="skillssh",
                    tags=fm.get("tags") or [],
                    version=str(fm.get("version", "")),
                    repo=f"https://github.com/{owner_repo}",
                )
            )

    if not installed:
        raise ValueError(
            f"No skills with valid frontmatter found in {owner_repo}.\n"
            f"You can also install directly with: npx skills add {owner_repo}"
        )

    return installed


# ---------------------------------------------------------------------------
# Creation
# ---------------------------------------------------------------------------


def create_skill_skeleton(name: str, dest_root: Path, description: str = "", tags: list[str] | None = None) -> Path:
    """Scaffold a new SKILL.md in dest_root/<name>/SKILL.md."""
    skill_dir = dest_root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_file = skill_dir / "SKILL.md"
    if skill_file.exists():
        raise FileExistsError(f"Skill already exists at {skill_file}")

    title = name.replace("-", " ").replace("_", " ").title()
    tags_str = str(tags or [])
    when_to_use = "Describe when an agent should use this skill."
    content = SKILL_TEMPLATE.format(
        name=name,
        description=description or f"TODO: describe what {name} does.",
        title=title,
        tags=tags_str,
        when_to_use=when_to_use,
    )
    skill_file.write_text(content, encoding="utf-8")
    return skill_dir


# ---------------------------------------------------------------------------
# Catalog (bundled skill listing)
# ---------------------------------------------------------------------------


def bundled_skill_roots() -> dict[str, Path]:
    """Return the bundled-skill root directories of every library that ships skills.

    ``genai_tk`` ships categorised skills in ``genai_tk/skills``; ``genai_graph``
    ships runtime skills auto-injected into every docgraph agent in
    ``genai_graph/agent/skills``. Both resolve from the installed (usually
    editable) package location, so they are the live upstream copies that
    applications should stay in sync with.
    """
    from importlib.resources import files as pkg_files

    roots: dict[str, Path] = {}
    for pkg, *parts in (("genai_tk", "skills"), ("genai_graph", "agent", "skills")):
        try:
            traversable = pkg_files(pkg)
            for part in parts:
                traversable = traversable / part
            root = Path(str(traversable))
            if root.is_dir():
                roots[pkg] = root
        except Exception:
            continue
    return roots


def find_shadowed_local_skills(project_dir: Path) -> list[str]:
    """Return drift warnings for project-local skills that shadow a bundled skill.

    A local skill with the same name as a library-bundled skill silently
    overrides the bundled copy for that project (``discover_all_skills`` resolves
    name collisions in favour of the local entry). When the two differ, the
    project runs stale discipline. Returns one warning per shadowed local skill
    whose SKILL.md differs from the bundled version; in-sync shadows are fine.
    """
    local_by_name = {
        s.name: s for s in discover_all_skills(project_dir) if s.source in ("custom", "community", "git", "skillssh")
    }
    warnings: list[str] = []
    for pkg, root in bundled_skill_roots().items():
        for upstream_md in sorted(root.rglob("SKILL.md")):
            name = upstream_md.parent.name
            local_skill = local_by_name.get(name)
            if local_skill is None:
                continue
            local_md = local_skill.path / "SKILL.md"
            if not local_md.exists():
                continue
            if local_md.read_text(encoding="utf-8") == upstream_md.read_text(encoding="utf-8"):
                continue
            upstream_fm = parse_frontmatter(upstream_md)
            version = f"v{upstream_fm['version']}" if upstream_fm.get("version") else "the bundled copy"
            warnings.append(
                f"local skill '{name}' ({local_skill.path}) differs from the {pkg} {version} "
                f"({upstream_md.parent}) — update or delete the local copy to stay in sync"
            )
    return warnings


def list_bundled_skills() -> list[SkillInfo]:
    """Return all skills shipped inside the genai_tk package."""
    from importlib.resources import files as pkg_files

    try:
        bundled_root = Path(str(pkg_files("genai_tk") / "skills"))
    except Exception:
        return []

    skills: list[SkillInfo] = []
    if bundled_root.is_dir():
        for sub in sorted(bundled_root.iterdir()):
            if sub.is_dir():
                found = discover_skills([sub], source="bundled")
                skills.extend(found)
    return skills
