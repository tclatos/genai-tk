"""Base models for YAML-driven Pydantic configuration objects.

Provides ``ConfigModel`` (and ``ProfiledConfig`` for ``default`` + named profile
sections) with ``from_yaml()``, ``from_config()``, ``from_yaml_dict()``,
``from_profile()``, and ``list_profiles()`` classmethods, plus ``_model`` YAML
metadata declaration and early validation via :func:`validate_config_models`.

Example:
    ```yaml
    # config/docgraph.yaml
    docgraph:
      _model: genai_graph.bench.config.DocGraphProfileConfig
      default:
        markdownize_profile: best
      fast:
        markdownize_profile: fast
    ```

    ```python
    from genai_tk.config_mgmt.config_model import ProfiledConfig


    class DocGraphProfileConfig(ProfiledConfig):
        config_section = "docgraph"
        config_file = "docgraph.yaml"
        markdownize_profile: str = "best"


    cfg = DocGraphProfileConfig.from_profile("fast")
    ```
"""

from __future__ import annotations

from abc import ABC
from pathlib import Path
from typing import Any, ClassVar, Literal, Self, cast

from omegaconf import DictConfig, ListConfig, OmegaConf
from pydantic import BaseModel

from genai_tk.config_mgmt.config_mngr import get_raw_config
from genai_tk.config_mgmt.import_utils import ImportResolver

# Reserved metadata keys allowed inside YAML config sections (e.g. ``_model``).
MODEL_META_KEYS: frozenset[str] = frozenset(
    {"_model", ":model", "_flow", ":flow", "_default_profile", ":default_profile"}
)


def strip_model_meta(data: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of *data* without reserved YAML metadata keys."""
    return {k: v for k, v in data.items() if k not in MODEL_META_KEYS}


def deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge *override* on top of *base* without mutating either."""
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = deep_merge_dicts(merged[k], v)
        else:
            merged[k] = v
    return merged


class ConfigModel(BaseModel, ABC):
    """Abstract base class for YAML-backed Pydantic configuration models.

    Subclass this instead of plain ``BaseModel`` to gain factory classmethods
    that streamline construction from YAML sources, OmegaConf global config,
    or named profile sections (``default`` + profile overlays).
    """

    config_section: ClassVar[str] = ""
    """Default top-level YAML key in ``global_config()`` (e.g. ``"docgraph"``)."""

    config_file: ClassVar[str] = ""
    """Optional standalone YAML filename under ``config/`` (e.g. ``"docgraph.yaml"``)."""

    config_mode: ClassVar[Literal["single", "profiles", "dict"]] = "single"
    """How ``validate_config_models`` validates the section when ``_model`` is set."""

    # ------------------------------------------------------------------
    # from_yaml — tri-source factory
    # ------------------------------------------------------------------

    @classmethod
    def from_yaml(
        cls,
        source: str | Path | dict[str, Any],
        *,
        top_key: str | None = None,
        resolve: bool = True,
    ) -> Self:
        """Construct an instance from a YAML string, file path, or dict."""
        raw = _parse_source(source, resolve=resolve)
        if top_key is not None:
            raw = raw.get(top_key, {})
        if isinstance(raw, dict):
            raw = strip_model_meta(raw)
        return cls.model_validate(raw)

    # ------------------------------------------------------------------
    # from_config — read from the global OmegaConf singleton
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, key: str | None = None) -> Self:
        """Construct an instance from the global config singleton."""
        from genai_tk.config_mgmt.config_mngr import global_config

        sec = key or cls.config_section
        if not sec:
            raise ValueError(f"{cls.__name__}.from_config() requires 'key' or ClassVar 'config_section'")
        return global_config().section(sec, cls)

    # ------------------------------------------------------------------
    # from_yaml_dict — dict-keyed factory
    # ------------------------------------------------------------------

    @classmethod
    def from_yaml_dict(
        cls,
        source: str | Path | dict[str, Any],
        *,
        top_key: str | None = None,
        inject_name: bool = True,
        resolve: bool = True,
    ) -> dict[str, Self]:
        """Construct a dict of named instances from a YAML source."""
        raw = _parse_source(source, resolve=resolve)
        if top_key is not None:
            raw = raw.get(top_key, {})
        if not isinstance(raw, dict):
            return {}

        result: dict[str, Self] = {}
        for k, v in raw.items():
            if k in MODEL_META_KEYS:
                continue
            if isinstance(v, dict):
                v = strip_model_meta(v)
                if inject_name and "name" in cls.model_fields and "name" not in v:
                    v = {**v, "name": k}
                elif inject_name and "name" not in v:
                    # Preserve legacy behavior when extra="allow" or model has 'name'
                    v = {**v, "name": k}
            result[k] = cls.model_validate(v)
        return result

    # ------------------------------------------------------------------
    # Profiled section helpers ("default" + named profile overrides)
    # ------------------------------------------------------------------

    @classmethod
    def _load_section_raw(
        cls,
        *,
        section: str | None = None,
        config_path: str | Path | None = None,
        project_root: Path | None = None,
    ) -> dict[str, Any]:
        """Load the raw mapping for a profiled config section."""
        sec = section or cls.config_section

        # 1. Explicit file path override
        if config_path is not None:
            path = Path(config_path)
            if not path.exists():
                return {}
            loaded = _load_file_with_context(path, project_root=project_root)
            if sec and sec in loaded and isinstance(loaded[sec], dict):
                return loaded[sec]
            return loaded

        # 2. Explicit project_root override (e.g. isolated unit tests)
        if project_root is not None and cls.config_file:
            candidate = _find_config_file(cls.config_file, project_root=project_root)
            if candidate is not None:
                loaded = _load_file_with_context(candidate, project_root=project_root)
                if sec and sec in loaded and isinstance(loaded[sec], dict):
                    return loaded[sec]
                return loaded
            return {}

        # 3. Standard path: global_config() (when aligned with current working directory)
        if sec:
            try:
                from genai_tk.config_mgmt.config_mngr import global_config

                cfg = global_config()
                cfg_proj = cfg.get_str("paths.project", default="")
                cwd_matches = not cfg_proj or Path(cfg_proj).resolve() == Path.cwd().resolve()
                if cwd_matches or not (cls.config_file and _find_config_file(cls.config_file, project_root=Path.cwd())):
                    raw_val = cfg.get(sec, default=None)
                    if raw_val is not None:
                        if isinstance(raw_val, (DictConfig, ListConfig)):
                            raw_val = OmegaConf.to_container(raw_val, resolve=True)
                        if isinstance(raw_val, dict):
                            return raw_val  # ty: ignore[invalid-explicit-return]
            except Exception:
                pass

        # 4. Fallback: standalone config/<config_file> in cwd
        if cls.config_file:
            candidate = _find_config_file(cls.config_file, project_root=Path.cwd())
            if candidate is not None:
                loaded = _load_file_with_context(candidate, project_root=Path.cwd())
                if sec and sec in loaded and isinstance(loaded[sec], dict):
                    return loaded[sec]
                return loaded

        return {}

    @classmethod
    def list_profiles(
        cls,
        *,
        section: str | None = None,
        config_path: str | Path | None = None,
        project_root: Path | None = None,
    ) -> list[str]:
        """Return configured profile names in order (``default`` first when present)."""
        raw = cls._load_section_raw(section=section, config_path=config_path, project_root=project_root)
        names = [k for k, v in raw.items() if k not in MODEL_META_KEYS and isinstance(v, dict)]
        if "default" in names:
            return ["default", *(n for n in names if n != "default")]
        return names

    @classmethod
    def from_profile(
        cls,
        profile: str | None = None,
        *,
        section: str | None = None,
        config_path: str | Path | None = None,
        project_root: Path | None = None,
        allow_missing: bool = False,
        **overrides: Any,
    ) -> Self:
        """Load and validate a named profile, inheriting defaults from ``default``.

        Args:
            profile: Profile name (defaults to ``_default_profile`` in YAML or ``"default"``).
            section: Override ``cls.config_section``.
            config_path: Optional explicit YAML file path.
            project_root: Optional project root directory for standalone loading and path resolution.
            allow_missing: When ``True``, return model defaults if the section/profile is absent.
            **overrides: Runtime field overrides (``None`` values are ignored).
        """
        raw = cls._load_section_raw(section=section, config_path=config_path, project_root=project_root)
        return cls._validate_profile_from_raw(
            raw,
            profile=profile,
            section_label=section or cls.config_section or cls.__name__,
            project_root=project_root,
            allow_missing=allow_missing,
            **overrides,
        )

    @classmethod
    def _validate_profile_from_raw(
        cls,
        raw: dict[str, Any],
        *,
        profile: str | None = None,
        section_label: str = "",
        project_root: Path | None = None,
        allow_missing: bool = False,
        **overrides: Any,
    ) -> Self:
        default_prof = raw.get("_default_profile") or raw.get(":default_profile") or "default"
        active = profile or str(default_prof)
        profiles = {k: v for k, v in raw.items() if k not in MODEL_META_KEYS and isinstance(v, dict)}

        if active not in profiles:
            if allow_missing:
                merged: dict[str, Any] = dict(profiles.get("default", {}))
            else:
                available = list(profiles.keys())
                raise KeyError(f"Profile '{active}' not found in '{section_label}'. Available profiles: {available}")
        else:
            base = profiles.get("default", {})
            merged = deep_merge_dicts(base, profiles[active]) if active != "default" else dict(base)

        merged = strip_model_meta(merged)

        if "profile_name" in cls.model_fields:
            merged.setdefault("profile_name", active)
        elif "name" in cls.model_fields:
            merged.setdefault("name", active)

        if project_root is not None and "project_root" in cls.model_fields:
            merged["project_root"] = project_root

        for k, v in overrides.items():
            if v is not None:
                merged[k] = v

        return cls.model_validate(merged)


class ProfiledConfig(ConfigModel, ABC):
    """Base class for configurations organized as ``default`` + named profile overrides."""

    config_mode: ClassVar[Literal["single", "profiles", "dict"]] = "profiles"


# ---------------------------------------------------------------------------
# Early validation of sections declaring `_model`
# ---------------------------------------------------------------------------


def validate_config_models(
    source: dict[str, Any] | DictConfig | None = None,
) -> dict[str, Any]:
    """Validate every top-level config section that declares a ``_model`` class path.

    Intended for early unit/CI verification that YAML files stay in sync with
    their associated Pydantic :class:`ConfigModel` classes.

    Args:
        source: Optional config mapping or ``DictConfig``. Defaults to ``global_config().root``.

    Returns:
        Mapping of ``section_name -> validated model or dict[profile_name, model]``.
    """
    if source is None:
        from genai_tk.config_mgmt.config_mngr import global_config

        cfg = global_config()
        merged_node = OmegaConf.merge(cfg.root, cfg.selected) if cfg.selected else cfg.root
    elif isinstance(source, DictConfig):
        merged_node = source
    elif isinstance(source, dict):
        merged_node = OmegaConf.create(source)
    else:
        raise TypeError(f"Unsupported config source: {type(source).__name__}")
    if not isinstance(merged_node, DictConfig):
        raise TypeError(f"Unsupported config source: {type(merged_node).__name__}")

    validated: dict[str, Any] = {}
    for key in merged_node.keys():
        key_str = str(key)
        if key_str.startswith(":"):
            continue
        sec_node = merged_node.get(key_str)
        if not isinstance(sec_node, (DictConfig, dict)):
            continue
        model_ref = sec_node.get("_model") or sec_node.get(":model")
        if not model_ref or not isinstance(model_ref, str):
            continue

        cls_obj = ImportResolver.import_from_qualified(model_ref)
        if not (isinstance(cls_obj, type) and issubclass(cls_obj, BaseModel)):
            raise TypeError(f"Section '{key_str}' _model '{model_ref}' is not a Pydantic BaseModel subclass")

        sec_dict = cast(
            "dict[str, Any]",
            OmegaConf.to_container(sec_node, resolve=True) if isinstance(sec_node, DictConfig) else dict(sec_node),
        )
        if not isinstance(sec_dict, dict):
            continue

        mode = getattr(cls_obj, "config_mode", "single")
        if mode == "single" and isinstance(sec_dict.get("default"), dict) and "default" not in cls_obj.model_fields:
            mode = "profiles"

        if mode == "profiles" and issubclass(cls_obj, ConfigModel):
            prof_names = [k for k, v in sec_dict.items() if k not in MODEL_META_KEYS and isinstance(v, dict)]
            validated[key_str] = {
                p: cls_obj._validate_profile_from_raw(sec_dict, profile=p, section_label=key_str) for p in prof_names
            }
        elif mode == "dict":
            items: dict[str, Any] = {}
            for k, v in sec_dict.items():
                if k in MODEL_META_KEYS:
                    continue
                if isinstance(v, dict):
                    v = strip_model_meta(v)
                    if "name" in cls_obj.model_fields and "name" not in v:
                        v = {**v, "name": k}
                items[k] = cls_obj.model_validate(v)
            validated[key_str] = items
        else:
            validated[key_str] = cls_obj.model_validate(strip_model_meta(sec_dict))

    return validated


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _find_config_file(filename: str, *, project_root: Path) -> Path | None:
    for candidate in (project_root / "config" / filename, project_root / filename):
        if candidate.exists():
            return candidate
    return None


def _load_file_with_context(path: Path, *, project_root: Path | None = None) -> dict[str, Any]:
    """Load a YAML file and resolve OmegaConf interpolations against context paths."""
    file_cfg = OmegaConf.load(path)
    if not isinstance(file_cfg, DictConfig):
        return {}

    root = project_root or Path.cwd()
    fallback_paths: dict[str, Any] = {
        "home": str(Path.home()),
        "project": str(root),
        "config": str(root / "config"),
        "data_root": str(root / "data"),
    }

    if project_root is None:
        try:
            raw_global = get_raw_config()
            merged = OmegaConf.merge(OmegaConf.create({"paths": fallback_paths}), raw_global, file_cfg)
        except Exception:
            merged = OmegaConf.merge(OmegaConf.create({"paths": fallback_paths}), file_cfg)
    else:
        merged = OmegaConf.merge(OmegaConf.create({"paths": fallback_paths}), file_cfg)

    if not isinstance(merged, DictConfig):
        return {}

    result: dict[str, Any] = {}
    for k in file_cfg.keys():
        key_str = str(k)
        try:
            result[key_str] = OmegaConf.to_container(merged[key_str], resolve=True)
        except Exception:
            result[key_str] = OmegaConf.to_container(file_cfg[key_str], resolve=False)
    return result


def _parse_source(source: str | Path | dict[str, Any], *, resolve: bool = True) -> dict[str, Any]:
    """Parse a tri-source input into a plain Python dict."""
    if isinstance(source, dict):
        return source

    if isinstance(source, Path):
        if resolve:
            return _load_file_with_context(source)
        cfg = OmegaConf.load(source)
        return OmegaConf.to_container(cfg, resolve=False)  # type: ignore[return-value]  # ty: ignore[invalid-explicit-return]  # paired: mypy ignores this line too

    if isinstance(source, str):
        import yaml as _yaml

        parsed = _yaml.safe_load(source)

        if resolve and parsed and isinstance(parsed, dict):
            try:
                omega_node = OmegaConf.create(parsed)
                merged = OmegaConf.merge(get_raw_config(), omega_node)
                res: dict[str, Any] = {}
                for k in parsed:
                    res[k] = OmegaConf.to_container(merged[k], resolve=True)
                return res
            except Exception:
                pass

        return parsed if isinstance(parsed, dict) else {}

    raise TypeError(f"source must be str, Path, or dict — got {type(source).__name__}")
