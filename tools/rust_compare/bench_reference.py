from importlib import import_module
from pathlib import Path
import sys


def run(module_name, round_output):
    module = import_module(module_name)
    module.OUTPUT = round_output
    module.main()


if __name__ == "__main__":
    module, output = sys.argv[1:3]
    del sys.argv[1:3]
    run(module, Path(output))
