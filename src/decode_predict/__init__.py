"""Keep the isolated CPU model environment independent of CLI dependencies."""


def __getattr__(name):
    if name == "main":
        from .cli import main

        return main
    raise AttributeError(name)
