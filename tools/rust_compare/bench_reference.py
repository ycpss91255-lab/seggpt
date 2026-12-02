from importlib import import_module
from pathlib import Path
import sys


def run(module_name, round_output):
    module = import_module(module_name)
    save_result = module.save_result

    def save_to_round(directory, *args, **kwargs):
        return save_result(round_output / directory.name, *args, **kwargs)

    module.save_result = save_to_round
    try:
        module.main()
    finally:
        module.save_result = save_result


if __name__ == "__main__":
    module, output = sys.argv[1:3]
    del sys.argv[1:3]
    run(module, Path(output))
