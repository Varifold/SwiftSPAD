"""Name-based registries for frontends, backbones and datasets.

Components can be referred to in configs in three ways:

* a registered name, e.g. ``unet``;
* an import path, e.g. ``my_package.models:MyNet`` (or ``my_package.models.MyNet``);
* a file path, e.g. ``path/to/my_model.py:MyNet``.

The last two mean that your own code does not have to be registered or installed.
"""
from __future__ import annotations

import importlib
import importlib.util
import inspect
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional


class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: Dict[str, Any] = {}
        self._aliases: Dict[str, tuple] = {}

    def register(self, name: Optional[str] = None, aliases: Iterable[str] = ()) -> Callable:
        """Decorator that registers a class or factory function under ``name`` (default: its own name)."""

        def decorator(obj):
            main = (name or obj.__name__).lower()
            extra = tuple(a.lower() for a in aliases)
            for key in (main, *extra):
                if key in self._items and self._items[key] is not obj:
                    raise KeyError(f"{self.kind} '{key}' is already registered")
                self._items[key] = obj
            self._aliases[main] = extra
            return obj

        return decorator

    def names(self):
        """Registered names without aliases."""
        return sorted(self._aliases)

    def describe(self) -> str:
        return ", ".join(f"{n} ({'/'.join(self._aliases[n])})" if self._aliases[n] else n for n in self.names())

    def __contains__(self, name: str) -> bool:
        return isinstance(name, str) and name.lower() in self._items

    def get(self, name: Any):
        if not isinstance(name, str):
            return name  # already a class or callable
        key = name.lower()
        if key in self._items:
            return self._items[key]
        if ":" in name or "." in name:
            return import_object(name)
        raise KeyError(
            f"Unknown {self.kind} '{name}'. Registered: {', '.join(self.names())}. "
            f"You can also give an import path ('package.module:Name') or a file path ('path/to/file.py:Name')."
        )


FRONTENDS = Registry("frontend")
BACKBONES = Registry("backbone")
DATASETS = Registry("dataset")

register_frontend = FRONTENDS.register
register_backbone = BACKBONES.register
register_dataset = DATASETS.register


def import_object(spec: str):
    """Load an object from ``'package.module:Name'``, ``'package.module.Name'`` or ``'path/to/file.py:Name'``."""
    if ":" in spec and not _is_windows_drive_only(spec):
        module_part, attr = spec.rsplit(":", 1)
    else:
        module_part, attr = spec.rsplit(".", 1)
    if module_part.endswith(".py") or "/" in module_part or "\\" in module_part:
        module = load_module_from_file(module_part)
    else:
        module = importlib.import_module(module_part)
    obj = module
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def _is_windows_drive_only(spec: str) -> bool:
    # "C:\\models\\net.py.Net" has a colon only after the drive letter.
    return len(spec) > 2 and spec[1] == ":" and spec.count(":") == 1


def load_module_from_file(path_str: str):
    """Import a Python file as a module.

    The file's folder is put on ``sys.path`` and the module is imported under its file name, so that classes
    defined in it can be pickled (needed by DataLoader workers on platforms that spawn processes) and so that the
    file can import its neighbours.
    """
    path = Path(path_str).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"No such Python file: {path}")
    parent = str(path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    name = path.stem
    module = sys.modules.get(name)
    if module is None:
        try:
            module = importlib.import_module(name)
        except ImportError:
            module = None
    if module is not None and _same_file(getattr(module, "__file__", None), path):
        return module
    # Name clash with another module: load under a unique name instead.
    unique = f"_swiftspad_user_{name}_{abs(hash(str(path)))}"
    if unique in sys.modules:
        return sys.modules[unique]
    spec = importlib.util.spec_from_file_location(unique, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique] = module
    spec.loader.exec_module(module)
    return module


def _same_file(a: Optional[str], b: Path) -> bool:
    try:
        return a is not None and Path(a).resolve() == b
    except OSError:
        return False


def import_plugins(modules: Optional[Iterable[str]]) -> None:
    """Import modules (dotted names or ``.py`` paths) so that their ``@register_*`` decorators run."""
    for item in modules or []:
        if item.endswith(".py") or "/" in item or "\\" in item:
            load_module_from_file(item)
        else:
            importlib.import_module(item)


def accepts_argument(fn: Callable, name: str, allow_var_kwargs: bool = True) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return allow_var_kwargs
    if name in params:
        return True
    return allow_var_kwargs and any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def filter_kwargs(fn: Callable, kwargs: Mapping[str, Any], what: str) -> Dict[str, Any]:
    """Drop keyword arguments that ``fn`` does not take, with a warning (handy when a sweep switches types)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    kept = {k: v for k, v in kwargs.items() if k in params}
    dropped = sorted(set(kwargs) - set(kept))
    if dropped:
        warnings.warn(f"{what} ignores {', '.join(dropped)}", stacklevel=3)
    return kept
