"""One entry point for Tensor64 training and matched kernel experiments."""
import json
import os

from .experiment import EXPERIMENTS, plan


def parse(args=None):
    try:
        import tyro
    except ModuleNotFoundError as exc:
        if exc.name != "tyro":
            raise
        raise SystemExit("Install the CLI with python -m pip install -r trainer_core/requirements-cli.txt")
    return tyro.extras.subcommand_cli_from_dict(
        EXPERIMENTS, prog="python -m trainer_core", description=__doc__, args=args,
    )


def main(args=None):
    recipe = parse(args)
    launch = plan(recipe)
    print(json.dumps({"event": "plan", **launch}), flush=True)
    if not recipe.dry_run:
        if "LOCAL_RANK" in os.environ:
            raise SystemExit("The experiment launcher runs torchrun itself. Launch it once per machine.")
        os.execv(launch["argv"][0], launch["argv"])


if __name__ == "__main__":
    main()

