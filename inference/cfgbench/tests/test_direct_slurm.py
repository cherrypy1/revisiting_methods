import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cfgbench.core.direct_slurm import python_for, states, submit, walltime_for, worker_command


class DirectSlurmTests(unittest.TestCase):
    def test_python_and_walltimes(self):
        self.assertEqual(
            python_for("eval", "geneval"),
            Path.home() / ".venv_geneval_eval" / "bin" / "python",
        )
        self.assertEqual(
            python_for("eval", "dpg"),
            Path.home() / "_.venv" / ".venv" / "bin" / "python",
        )
        self.assertEqual(walltime_for("eval", "geneval"), "5:00:00")
        self.assertEqual(walltime_for("eval", "dpg"), "1:20:00")
        self.assertEqual(walltime_for("eval", "oneig", "text"), "1:20:00")
        self.assertEqual(walltime_for("eval", "oneig", "reasoning"), "1:20:00")
        self.assertEqual(walltime_for("eval", "oneig", "object"), "6:00:00")

    def test_worker_command_uses_explicit_venv(self):
        command = worker_command(Path("/repo"), Path("/run/shard.json"), "eval", "geneval")
        self.assertIn("~/.venv_geneval_eval", command.replace(str(Path.home()), "~"))
        self.assertIn("module load gnu14/14.1", command)
        self.assertIn("-m cfgbench worker --shard /run/shard.json", command)

    def test_submit_requests_one_v100(self):
        result = subprocess.CompletedProcess([], 0, "Submitted batch job 123\n", "")
        with tempfile.TemporaryDirectory() as tmp, patch(
            "cfgbench.core.direct_slurm._run", return_value=result
        ) as run:
            job_id = submit(
                Path("/repo"),
                Path("/run/shard.json"),
                Path(tmp),
                "eval",
                "oneig",
                "object",
            )
        args = run.call_args.args[0]
        self.assertEqual(job_id, "123")
        self.assertEqual(args[args.index("--gres") + 1], "gpu:v100:1")
        self.assertEqual(args[args.index("-t") + 1], "6:00:00")

    def test_submit_forwards_walltime(self):
        result = subprocess.CompletedProcess([], 0, "Submitted batch job 124\n", "")
        with tempfile.TemporaryDirectory() as tmp, patch(
            "cfgbench.core.direct_slurm._run", return_value=result
        ) as run:
            submit(
                Path("/repo"),
                Path("/run/shard.json"),
                Path(tmp),
                "gen",
                "dpg",
                walltime="2:00:00",
            )
        args = run.call_args.args[0]
        self.assertEqual(args[args.index("-t") + 1], "2:00:00")

    def test_states_reads_user_queue_and_filters_jobs(self):
        result = subprocess.CompletedProcess(
            [], 0, "12|RUNNING\n99|PENDING\n", ""
        )
        with patch("cfgbench.core.direct_slurm._run", return_value=result) as run:
            value = states(["12"])
        self.assertEqual(value, {"12": "RUNNING"})
        self.assertEqual(
            run.call_args.args[0],
            ["squeue", "-h", "-u", "assergievskii", "-o", "%i|%T"],
        )


if __name__ == "__main__":
    unittest.main()
