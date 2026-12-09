"""Plugin architecture for extensible MLRepro adapters, collectors, and templates."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
from typing import Any, Callable, Dict, List, Optional


PLUGIN_CATEGORIES = (
    "framework_adapter",
    "dataset_fingerprinter",
    "hardware_monitor",
    "artifact_handler",
    "metric_collector",
    "report_template",
)


class PluginRegistry:
    """Central registry for MLRepro extension plugins."""

    def __init__(self) -> None:
        self._plugins: Dict[str, Dict[str, Any]] = {
            cat: {} for cat in PLUGIN_CATEGORIES
        }

    def register(self, category: str, name: str, plugin: Any) -> None:
        """Register a plugin under one of the supported categories."""
        if category not in self._plugins:
            raise ValueError(
                f"Unknown plugin category {category!r}. Expected one of {PLUGIN_CATEGORIES}"
            )
        self._plugins[category][name] = plugin

    def unregister(self, category: str, name: str) -> None:
        """Remove a registered plugin if present."""
        if category in self._plugins:
            self._plugins[category].pop(name, None)

    def get(self, category: str, name: str) -> Optional[Any]:
        """Look up a plugin by category and name."""
        return self._plugins.get(category, {}).get(name)

    def list_plugins(self, category: Optional[str] = None) -> Dict[str, List[str]]:
        """List registered plugin names by category."""
        if category is not None:
            return {category: sorted(self._plugins.get(category, {}).keys())}
        return {cat: sorted(items.keys()) for cat, items in self._plugins.items()}

    def iter_plugins(self, category: str) -> Dict[str, Any]:
        """Return a shallow copy of plugins registered in ``category``."""
        return dict(self._plugins.get(category, {}))

    def discover_entry_points(self, group: str = "mlrepro.plugins") -> int:
        """Discover and load plugins advertised via Python entry points."""
        loaded = 0
        try:
            eps = importlib_metadata.entry_points()
            selected = (
                eps.select(group=group)
                if hasattr(eps, "select")
                else eps.get(group, [])
            )
            for ep in selected:
                obj = ep.load()
                if callable(obj) and hasattr(obj, "register_mlrepro"):
                    obj.register_mlrepro(self)
                    loaded += 1
                elif isinstance(obj, tuple) and len(obj) == 2:
                    self.register(str(obj[0]), ep.name, obj[1])
                    loaded += 1
        except Exception:
            pass
        return loaded


default_registry = PluginRegistry()


def register_plugin(category: str, name: str, plugin: Any = None) -> Any:
    """Register a plugin directly or use as a decorator ``@register_plugin(cat, name)``."""
    if plugin is not None:
        default_registry.register(category, name, plugin)
        return plugin

    def decorator(target: Callable[..., Any]) -> Callable[..., Any]:
        default_registry.register(category, name, target)
        return target

    return decorator
