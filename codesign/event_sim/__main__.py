"""Dispatch to Tick's planning and replay front ends without conflating their costs."""
import argparse
from importlib import import_module
import sys


COMMANDS = dict(stream="buffer_stream", native="v8_native_search",
                public="public_tick", packed="t1_packed", replay="cli",
                gaps="v6_attribution", token="v6_token_search")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=(*COMMANDS,"reader"))
    mode = p.parse_args(sys.argv[1:2]).mode
    del sys.argv[1]
    if mode == "reader":
        from .buffer_reader import main as run
    else:
        run = import_module("."+COMMANDS[mode],__package__).main
    run()


if __name__ == "__main__":
    main()
