import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cfgbench.benchmarks.base import PromptSpec
from cfgbench.core.layout import CampaignPaths, ItemRef, build_sidecar, read_json, write_json_atomic
from cfgbench.core.shard import Shard
from cfgbench.core.worker import _check_tiif_judge, _run_eval


PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c63f8ffffff7f0009fb03fd2a86e38a0000000049454e44ae426082"
)


class Bench:
    def prompts(self):
        return [PromptSpec("0", "first", "dpg"), PromptSpec("1", "second", "dpg")]

    def evaluate(self, items, workdir):
        return {item.item_id: {"score": 2} for item in items}

    def summarize(self, metrics, prompts):
        return {"by_category": {}, "overall": {"n": len(metrics)}, "n": len(metrics)}


class Log:
    def info(self, *args):
        pass

    def warning(self, *args):
        pass


class WorkerTests(unittest.TestCase):
    def test_tiif_worker_requires_recorded_judge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            judge = root / "judge"
            judge.mkdir()
            run_path = root / "run.json"
            write_json_atomic(run_path, {"tiif_judge": str(judge.resolve())})
            shard = Shard("sana", "cfg", "tiif", "eval", [], tmp,
                          run_config=str(run_path))
            with patch.dict(os.environ, {"TIIF_JUDGE": str(judge)}):
                _check_tiif_judge(shard)
            with patch.dict(os.environ, {"TIIF_JUDGE": str(root / "other")}):
                with self.assertRaisesRegex(RuntimeError, "run.json"):
                    _check_tiif_judge(shard)
            shard.bench = "geneval"
            with patch.dict(os.environ, {"TIIF_JUDGE": ""}):
                _check_tiif_judge(shard)

    def test_resumed_validation_summarizes_old_and_new_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = CampaignPaths(Path(tmp)).ensure()
            write_json_atomic(paths.run_config, {"fingerprint": "abc"})
            refs = [
                ItemRef("flux2_klein_base", "cfg", "dpg", "dpg", str(index), 0)
                for index in range(2)
            ]
            for index, ref in enumerate(refs):
                image = paths.image(ref)
                image.parent.mkdir(parents=True, exist_ok=True)
                image.write_bytes(PNG)
                side = build_sidecar(
                    ref,
                    text=str(index),
                    seed=0,
                    params={},
                    gen_time_s=1,
                    metrics={"score": 1} if index == 0 else None,
                    run_fingerprint="abc",
                )
                write_json_atomic(paths.sidecar(ref), side)
            shard = Shard(
                "flux2_klein_base",
                "cfg",
                "dpg",
                "eval",
                [refs[1].item_id],
                str(paths.root),
                fingerprint="abc",
            )
            with patch("cfgbench.core.worker.get_benchmark", return_value=Bench()):
                _run_eval(shard, paths, Log(), "local")
            summary = read_json(paths.summary_bench("flux2_klein_base", "cfg", "dpg"))
        self.assertEqual(summary["n"], 2)


if __name__ == "__main__":
    unittest.main()
