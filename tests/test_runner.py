"""Small offline checks for the one-command entry point."""

import hashlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import run
from price import resources, review


class Resources(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.assets = self.root / "assets"
        self.assets.mkdir()
        root = patch.object(resources, "ROOT", self.root)
        assets = patch.object(resources, "ASSETS", self.assets)
        root.start()
        assets.start()
        self.addCleanup(root.stop)
        self.addCleanup(assets.stop)

    def test_explicit_folder_and_single_csv(self):
        file = self.root / "test.csv"
        file.write_text("test", encoding="utf-8")
        for path in (self.root, file):
            self.assertEqual(resources.data_dir(["test.csv"], path), self.root)

    def test_zip_uses_selected_member_only(self):
        f = self.root / "task.zip"
        data = b"example"
        with zipfile.ZipFile(f, "w") as z:
            z.writestr("data/val.csv", data)
            z.writestr("data/test.csv", b"irrelevant")
        with patch.dict(resources.MANIFEST["data"], {"val.csv": hashlib.sha256(data).hexdigest()}):
            folder = resources.data_dir(["val.csv"], f)
        self.assertEqual((folder / "val.csv").read_bytes(), data)
        self.assertFalse((folder / "test.csv").exists())

    def test_failed_validation_preserves_existing_file(self):
        dest = self.root / "old"
        dest.write_bytes(b"old")
        with self.assertRaises(ValueError):
            resources.verified_copy(io.BytesIO(b"wrong"), dest, "0" * 64, 20)
        self.assertEqual(dest.read_bytes(), b"old")
        self.assertFalse(list(self.root.glob("*.part")))

    def test_optional_weight_pack(self):
        name = "qa/0/layers.safetensors"
        b = b"example"
        sha = hashlib.sha256(b).hexdigest()
        (self.assets / "v5-weights.json").write_text(
            json.dumps({name: {"bytes": len(b), "sha256": sha}})
        )
        with zipfile.ZipFile(self.root / "v5-weights.zip", "w") as archive:
            archive.writestr("weights/light/" + name, b)
        with patch.object(resources.drive, "download") as fetch, redirect_stdout(io.StringIO()):
            target = resources.v5_weights()
            self.assertTrue((self.root / "v5-weights.zip").is_file())
            self.assertEqual(resources.v5_weights(), target)
            fetch.assert_not_called()
        self.assertEqual((target / name).read_bytes(), b)

    def test_auto_install_reuse_and_repair(self):
        name = "full/0/layers.safetensors"
        data = b"weights"
        (self.assets / "v5-weights.json").write_text(
            json.dumps({name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}})
        )
        (self.assets / "v5-download.json").write_text("{}")
        temp = self.root / "auto.part"

        def pack(*args):
            with zipfile.ZipFile(temp, "w") as z:
                z.writestr("weights/light/" + name, data)
            return temp

        with (
            patch.object(resources.drive, "download", side_effect=pack) as get,
            redirect_stdout(io.StringIO()),
        ):
            target = resources.v5_weights()
            self.assertFalse(temp.exists())
            self.assertEqual(resources.v5_weights(), target)
            self.assertEqual(get.call_count, 1)
            (target / name).write_bytes(b"damaged")
            self.assertEqual(resources.v5_weights(), target)
            self.assertEqual(get.call_count, 2)
            self.assertEqual((target / name).read_bytes(), data)

    def test_independent_commands_only_load_the_selected_model(self):
        for task, model, output in (
            ("ruroberta", "light", "v5"),
            ("v5", "light", "v5"),
            ("qwen", "heavy", "qwen"),
        ):
            with (
                self.subTest(task=task),
                patch.object(sys, "argv", ["run.py", task]),
                patch.dict(run.os.environ, {}),
                patch.object(run, "ROOT", self.root),
                patch.object(run, "runtime", return_value="python") as runtime,
                patch.object(run, "data_dir", return_value=self.root),
                patch.object(run, "verify_adapter") as verify,
                patch.object(run, "v5_weights", return_value=self.root / "release") as get,
                patch.object(run, "sha", return_value="custom"),
                patch.object(run, "execute") as execute,
                redirect_stdout(io.StringIO()),
            ):
                run.main()
                runtime.assert_called_once_with(model, False)
                self.assertEqual(execute.call_count, 2)
                cli = execute.call_args.args
                self.assertEqual(cli[1:4], ("-m", "price", model))
                self.assertEqual(
                    cli[cli.index("--output") + 1], self.root / "runs" / output / "answer.csv"
                )
                if model == "light":
                    get.assert_called_once_with(None)
                    verify.assert_not_called()
                else:
                    verify.assert_called_once_with("final")
                    get.assert_not_called()

    def test_both_uses_release_without_training(self):
        with (
            patch.object(sys, "argv", ["run.py", "both"]),
            patch.dict(run.os.environ, {}),
            patch.object(run, "runtime", return_value="python"),
            patch.object(run, "data_dir", return_value=self.root),
            patch.object(run, "verify_adapter") as verify,
            patch.object(run, "execute") as execute,
            patch.object(run, "v5_weights", return_value=self.root / "release") as get,
            patch.object(run, "predict") as predict,
            redirect_stdout(io.StringIO()),
        ):
            run.main()
            verify.assert_called_once_with("final")
            get.assert_called_once_with(None)
            self.assertEqual([x.args[1] for x in predict.call_args_list], ["heavy", "light"])
            self.assertEqual(predict.call_args.args[5], self.root / "release")
            self.assertEqual(execute.call_count, 2)
            self.assertTrue(all(call.args[1] == "-c" for call in execute.call_args_list))

    def test_drive_failure_never_starts_training(self):
        with (
            patch.object(sys, "argv", ["run.py", "v5", "--current-env"]),
            patch.dict(run.os.environ, {}),
            patch.object(run, "data_dir", return_value=self.root),
            patch.object(run, "execute") as execute,
            patch.object(run, "v5_weights", side_effect=RuntimeError("Drive error")),
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "Drive error"),
        ):
            try:
                run.main()
            finally:
                self.assertEqual(execute.call_count, 1)
                self.assertEqual(execute.call_args.args[1], "-c")


class Review(unittest.TestCase):
    def test_offsets_use_original_buyer_spelling(self):
        row = {"chat_id": "007", "payload": json.dumps([{"side": False, "text": "До 12,5к!"}])}
        record = {"model": "v5", "row": 0, "turn": 0, "start": 3, "end": 8}
        predictions = review.restore([row], [record])
        self.assertEqual(predictions["v5"]["007"], "12,5к")
        self.assertEqual(predictions["qwen"]["007"], "NONE")
        with self.assertRaises(ValueError):
            review.restore([row], [record, record])
        row["payload"] = json.dumps([{"side": True, "text": "До 12,5к!"}])
        with self.assertRaises(ValueError):
            review.restore([row], [record])

    def test_adapter_and_split_selection(self):
        for validation in (True, False):
            with patch.object(run, "execute") as execute, redirect_stdout(io.StringIO()):
                with patch.object(run, "sha", return_value="custom"):
                    run.predict(
                        "python", "heavy", Path("input"), Path("result"), [], None, validation
                    )
                cli = execute.call_args_list[0].args
                self.assertEqual("--validation" in cli, validation)
                self.assertIn(Path("input") / ("val.csv" if validation else "test.csv"), cli)
                self.assertEqual(execute.call_count, 2 if validation else 1)

    def test_both_val_runs_comparison(self):
        def fake_run(name, args):
            return run.Run("python", Path("input"), Path("runs") / name)

        with (
            patch.object(sys, "argv", ["run.py", "both", "--val"]),
            patch.object(run, "run", side_effect=fake_run),
            patch.object(run, "execute") as execute,
            patch.dict(run.os.environ, {}),
        ):
            run.main()
            execute.assert_called_once_with(
                "python",
                "-m",
                "price.compare",
                Path("input/val.csv"),
                Path("runs/light/val.csv"),
                Path("runs/heavy/val.csv"),
            )


if __name__ == "__main__":
    unittest.main()
