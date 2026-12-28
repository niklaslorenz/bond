from argparse import ArgumentParser
from typing import NoReturn


class CommandArgumentParser(ArgumentParser):
    """Argument parser that reports errors without exiting interactive apps."""

    def error(self, message: str) -> NoReturn:
        # ArgumentParser.error() normally prints to stderr and raises SystemExit.
        # Interactive frontends need the original message through their own
        # notification/error handling instead.
        raise ValueError(message)
