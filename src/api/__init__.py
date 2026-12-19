"""Secure HTTP API; preserve public exports without constructing an app on provider import."""

from importlib import import_module

__all__ = ["app", "create_app"]


def __getattr__(name):
    if name in __all__:
        module = import_module(".app", __name__)
        globals().update(app=module.app, create_app=module.create_app)
        return globals()[name]
    raise AttributeError(name)
