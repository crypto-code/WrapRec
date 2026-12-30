# coding: utf-8
"""Wrapper registry.  Adding a wrapper = adding one module here with one ``@register_wrapper("name")`` class;
it is discovered automatically and selected with ``./run_improved.sh --wrapper name`` (``a+b`` stacks, inner first)."""
import importlib
import pkgutil

from .base import GeneralRecommenderWrapper

_REGISTRY = {}


class WrapperNotSupported(Exception):
    """Raised by ``build_model`` when the wrapper (stack) cannot wrap this backbone; main.py records the cell as SKIPPED."""


def register_wrapper(name):
    def deco(cls):
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(f'wrapper {name!r} registered twice')
        cls.name = name
        _REGISTRY[name] = cls
        return cls
    return deco


def _discover():
    for mod in pkgutil.iter_modules(__path__):
        if not mod.name.startswith('_') and mod.name not in ('base',) and not mod.ispkg:
            importlib.import_module(f'{__name__}.{mod.name}')


def available_wrappers():
    _discover()
    return sorted(_REGISTRY)


def get_wrapper(name):
    _discover()
    if name not in _REGISTRY:
        raise KeyError(f'unknown wrapper {name!r}; available: {", ".join(sorted(_REGISTRY))}')
    return _REGISTRY[name]


def wrapper_names(spec):
    """``'a+b'`` -> ``['a', 'b']`` (inner first)."""
    return [w for w in str(spec).split('+') if w]


def supports_stack(spec, backbone, config):
    """(ok, reason) for the whole ``a+b`` stack on a freshly built backbone."""
    names = wrapper_names(spec)
    for w in names:
        cls = get_wrapper(w)
        protocol = config.get('protocol', 'sequential')
        if protocol not in cls.protocols:
            return False, f'{w}: does not support the {protocol} batch protocol'
        if cls.standalone and len(names) > 1:
            return False, f'{w}: stand-alone wrapper, cannot be stacked'
        ok, why = cls.supports(backbone, config)
        if not ok:
            return False, f'{w}: {why}'
    return True, ''


__all__ = ['GeneralRecommenderWrapper', 'WrapperNotSupported', 'register_wrapper', 'get_wrapper', 'available_wrappers',
           'wrapper_names', 'supports_stack']
