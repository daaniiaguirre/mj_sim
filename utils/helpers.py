import argparse
import time
from contextlib import contextmanager


def Bool(x):
    return str(x).lower() in ["true", "1", "yes"]


def Callable(callable_name: str):
    # Get the function object from the global namespace
    callable = globals().get(callable_name)
    if callable is None or not callable(callable):
        raise argparse.ArgumentTypeError(f"Function '{callable_name}' not found")
    return callable


@contextmanager
def timer(context: str = None):
    t = time.perf_counter()

    yield

    if context is not None:
        print(f"{context}: Elapsed time:", time.perf_counter() - t)
    else:
        print("Elapsed time:", time.perf_counter() - t)
