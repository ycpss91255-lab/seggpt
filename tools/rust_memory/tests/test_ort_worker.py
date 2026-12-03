from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


WORKER = Path(__file__).resolve().parents[1] / "ort_worker.py"


class OrtWorkerTest(unittest.TestCase):
    def test_trim_runs_after_session_load_and_before_idle(self):
        for flag in ([], ["--malloc-trim"]):
            with self.subTest(flag=flag):
                events = []
                session = Mock()
                session.run.return_value = ["prediction"]
                trim = Mock(side_effect=lambda _pad: events.append("trim"))
                libraries = {
                    "onnxruntime": SimpleNamespace(InferenceSession=object()),
                    "common": SimpleNamespace(
                        OUTPUT=Path("output"), cases=lambda: [{"id": "sample", "refs": [1]}],
                        load=lambda _case: [SimpleNamespace(shape=(1, 1))],
                        inputs=lambda *_args: {}, postprocess=Mock(),
                    ),
                    "ort_py": SimpleNamespace(
                        cuda_session=lambda *_args: events.append("session") or session,
                    ),
                }
                with (
                    patch.dict(sys.modules, libraries),
                    patch.object(sys, "argv", [str(WORKER), "sample", *flag]),
                    patch("ctypes.CDLL", return_value=SimpleNamespace(malloc_trim=trim)),
                    patch("builtins.input", side_effect=("RUN", "EXIT")),
                    patch("builtins.print", side_effect=lambda event, **_kwargs: events.append(event)),
                ):
                    runpy.run_path(str(WORKER), run_name="__main__")
                self.assertEqual(events, ["session", *(["trim"] if flag else []), "IDLE", "INFER", "DONE"])
                if flag:
                    trim.assert_called_once_with(0)
                else:
                    trim.assert_not_called()
