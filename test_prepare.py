"""Подготовка воспроизводимого задания без сети, GPU и реальных переписок."""
import hashlib
import json
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from colab_run import unpack_job
from dataset import Chat, sha256_file
from features import Batch
from models import CROSS_ENC_SPEC, load_tokenizer
from pipeline import JOB_CODE, _pack_job, candidate_sha


class PrepareTests(unittest.TestCase):
    def test_pinned_tokenizer_with_and_without_local_copy(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            local = root / "local"
            spec = dict(CROSS_ENC_SPEC, local_tok=str(local))
            path = root / "tokenizer.json"
            path.write_bytes(b"fixture")
            hashes = {spec["revision"]: {path.name: sha256_file(path)}}
            with (
                patch("models._TOKENIZER_HASHES", hashes),
                patch("huggingface_hub.hf_hub_download", return_value=str(path)) as fetch,
                patch("transformers.AutoTokenizer.from_pretrained") as load,
            ):
                load_tokenizer(spec)
                fetch.assert_called_once_with(
                    repo_id=spec["hf_repo"], filename=path.name, revision=spec["revision"]
                )
                load.assert_called_once_with(root, local_files_only=True, use_fast=True)
                local.mkdir()
                path = path.rename(local / path.name)
                load_tokenizer(spec)
                self.assertEqual(fetch.call_count, 1)
                load.assert_called_with(local, local_files_only=True, use_fast=True)
                path.write_bytes(b"corrupted")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    load_tokenizer(spec)

    def test_job_from_another_directory_and_resume_guard(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            payload = Path("tab_data.npz")
            payload.write_bytes(b"test")
            archive = Path("job.zip")
            folder = Path("train")
            hashes = _pack_job(archive, (payload,))
            self.assertEqual(set(hashes), set(JOB_CODE))
            with ZipFile(archive) as job:
                self.assertEqual(set(job.namelist()), {*JOB_CODE, payload.name})
            unpack_job(archive, folder)
            for name in JOB_CODE:
                self.assertEqual(sha256_file(folder / name), hashes[name])
            before = sha256_file(archive)
            _pack_job(archive, (payload,))
            self.assertEqual(before, sha256_file(archive))
            unpack_job(archive, folder)
            payload.write_bytes(b"other")
            _pack_job(archive, (payload,))
            with self.assertRaisesRegex(RuntimeError, "другой запуск"):
                unpack_job(archive, folder)

    def test_candidate_digest_includes_indices_and_order(self):
        chats = [
            Chat("a", "Goods", ((False, "За 100 или 200?"),)),
            Chat("b", "Goods", ((False, "За 100?"),)),
        ]
        expected = json.dumps([(0, "100"), (0, "200"), (1, "100")]).encode()
        self.assertEqual(candidate_sha(Batch(chats)), hashlib.sha256(expected).hexdigest())
        self.assertNotEqual(candidate_sha(Batch(chats)), candidate_sha(Batch(chats[::-1])))


if __name__ == "__main__":
    unittest.main()
