"""Tokenizer-only CPU checks: real tiny BPE, no weights/network/inference."""
from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from src.benchmark.deepswe import capacity_prompts as prompts
from src.benchmark.deepswe.common import digest

FIXTURES = Path(__file__).parent / "fixtures" / "qwen3_8_27b"


def bpe_fixture():
    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    special = ["<unk>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    text = "Synthetic context-capacity measurement. Reply with a neutral acknowledgement. x capacity neutral synthetic item tree record z a b 0"
    backend.train_from_iterator([text] * 30 + ["xxxx xx x x abc abcabc"] * 30,
                               trainers.BpeTrainer(vocab_size=512, special_tokens=special, show_progress=False,
                                                   initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", additional_special_tokens=special[1:],
                                       model_max_length=prompts.CONTEXT_LIMIT)
    tokenizer.chat_template = (FIXTURES / "chat_template.jinja").read_text()
    return tokenizer


def health(tokenizer):
    return {"model": prompts.MODEL, "model_revision": prompts.REVISION, "resolved_model_revision": prompts.REVISION,
            "tokenizer": prompts.MODEL, "tokenizer_revision": prompts.REVISION, "resolved_tokenizer_revision": prompts.REVISION,
            "tool_parser_family": "qwen3_5_xml", "context_limit": prompts.CONTEXT_LIMIT,
            "chat_template_kwargs": {"enable_thinking": False, "preserve_thinking": True},
            "tokenizer_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
            "chat_template_sha256": hashlib.sha256(tokenizer.get_chat_template(tools=[]).encode()).hexdigest(),
            "software_versions": {name: importlib.metadata.version(name) for name in ("transformers", "tokenizers")}}


class TestCapacityPromptConstruction(unittest.TestCase):
    def setUp(self):
        self.tokenizer = bpe_fixture()
        self.info = health(self.tokenizer)

    def test_all_five_exact_targets_use_real_bpe_and_official_template_without_quadratic_growth(self):
        self.assertLess(len(self.tokenizer.encode("xxxx", add_special_tokens=False)), 4)
        original = deepcopy(self.info)
        apply_template = self.tokenizer.apply_chat_template
        with patch.object(self.tokenizer, "apply_chat_template", wraps=apply_template) as render:
            for target in prompts.CAPACITY_TARGETS:
                with self.subTest(target=target):
                    before = render.call_count
                    messages = prompts.build_capacity_messages(self.tokenizer, self.info, target)
                    identity = prompts.rendered_capacity_identity(self.tokenizer, self.info, messages)
                    self.assertEqual(identity["prompt_tokens"], target)
                    self.assertEqual(identity["prompt_token_ids_sha256"], digest(identity["prompt_token_ids"]))
                    self.assertEqual(identity["messages_sha256"], digest(messages))
                    self.assertEqual(identity["content_sha256"], hashlib.sha256(messages[1]["content"].encode()).hexdigest())
                    self.assertEqual(identity["max_tokens"], 1)
                    self.assertLessEqual(target + 1, prompts.CONTEXT_LIMIT)
                    self.assertLess(render.call_count - before, 20)
                    self.assertEqual([message["role"] for message in messages], ["system", "user"])
                    self.assertTrue(messages[1]["content"].isascii())
            for call in render.call_args_list:
                self.assertEqual(call.kwargs["tools"], [])
                self.assertIs(call.kwargs["add_generation_prompt"], True)
                self.assertIs(call.kwargs["return_dict"], False)
                self.assertIs(call.kwargs["enable_thinking"], False)
                self.assertIs(call.kwargs["preserve_thinking"], True)
        self.assertEqual(self.info, original)

    def test_trim_and_bpe_suffix_boundary_merges_are_counted_by_full_render(self):
        self.tokenizer.chat_template = ("{% for message in messages %}{{message['role']}}:{{message['content'] | trim}}"
                                        "{% endfor %}x[assistant]{% if not enable_thinking %}<think></think>{% endif %}")
        self.info = health(self.tokenizer)
        messages = prompts.build_capacity_messages(self.tokenizer, self.info, 8191)
        ids = prompts.render_capacity_ids(self.tokenizer, self.info, messages)
        text = self.tokenizer.apply_chat_template(messages, tools=[], tokenize=False, add_generation_prompt=True,
                                                  return_dict=False, **self.info["chat_template_kwargs"])
        self.assertEqual(len(ids), 8191)
        self.assertEqual(self.tokenizer.encode(text, add_special_tokens=False), ids)
        self.assertNotEqual(len(self.tokenizer.encode(messages[1]["content"], add_special_tokens=False)), 8191)

    def test_long_decode_instability_fails_closed_with_bounded_attempts(self):
        decode = self.tokenizer.decode
        full_attempts = []
        def unstable(ids, **kwargs):
            if len(ids) > 1000:
                full_attempts.append(len(ids))
                return " x"
            return decode(ids, **kwargs)
        with patch.object(self.tokenizer, "decode", side_effect=unstable):
            with self.assertRaisesRegex(ValueError, "Cannot construct"):
                prompts.build_capacity_messages(self.tokenizer, self.info, 4096)
        self.assertLessEqual(len(full_attempts), 8)

    def test_negative_ids_invalid_targets_and_nonempty_tools_are_rejected(self):
        for value in (True, 0, -1, prompts.CONTEXT_LIMIT, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                prompts.build_capacity_messages(self.tokenizer, self.info, value)
        with self.assertRaisesRegex(ValueError, "tools"):
            prompts.build_capacity_messages(self.tokenizer, self.info, 1024, tools=[{"type": "function"}])
        messages = prompts.build_capacity_messages(self.tokenizer, self.info, 1024)
        with patch.object(self.tokenizer, "apply_chat_template", return_value=[-1]):
            with self.assertRaisesRegex(ValueError, "integer"):
                prompts.render_capacity_ids(self.tokenizer, self.info, messages)
        with patch.object(self.tokenizer, "encode", return_value=[-1]):
            with self.assertRaisesRegex(ValueError, "integer"):
                prompts.build_capacity_messages(self.tokenizer, self.info, 1024)

    def test_health_pin_template_and_backend_drift_are_not_relaxed(self):
        for change in ({"tokenizer_revision": "0" * 40}, {"context_limit": 32768},
                       {"chat_template_kwargs": {"enable_thinking": 0, "preserve_thinking": True}},
                       {"chat_template_sha256": "0" * 64}, {"tokenizer_sha256": "0" * 64}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                prompts.build_capacity_messages(self.tokenizer, self.info | change, 1024)
        with self.assertRaisesRegex(ValueError, "matching tokenizer software"):
            prompts.build_capacity_messages(self.tokenizer, self.info | {"tokenizer_sha256": "0" * 64,
                "software_versions": {"transformers": "other", "tokenizers": "other"}}, 1024)


class TestOfflineCapacityTokenizerLoader(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.tokenizer = bpe_fixture()
        self.info = health(self.tokenizer)
        self.repository = self.root / ("models--" + prompts.MODEL.replace("/", "--"))
        self.snapshot = self.repository / "snapshots" / prompts.REVISION
        self.snapshot.mkdir(parents=True)
        for name in ("tokenizer_config.json", "chat_template.jinja"):
            shutil.copy2(FIXTURES / name, self.snapshot / name)
        (self.snapshot / "tokenizer.json").write_text(self.tokenizer.backend_tokenizer.to_str())
        self.hub_calls = []

    def cached(self, repo, filename, **kwargs):
        self.hub_calls.append((repo, filename, kwargs))
        return str(self.snapshot / filename)

    def from_pretrained(self, *args, **kwargs):
        tokenizer = deepcopy(self.tokenizer)
        tokenizer._tokenizer = Tokenizer.from_file(str(self.snapshot / "tokenizer.json"))
        tokenizer.chat_template = (self.snapshot / "chat_template.jinja").read_text()
        tokenizer.init_kwargs.pop("_commit_hash", None)
        return tokenizer

    def test_loader_uses_only_fixed_cached_files_and_never_network_or_weights(self):
        with patch("socket.socket.connect", side_effect=AssertionError("No network permitted")), \
             patch("huggingface_hub.hf_hub_download", side_effect=self.cached), \
             patch("transformers.AutoTokenizer.from_pretrained", side_effect=self.from_pretrained) as load:
            tokenizer = prompts.load_capacity_tokenizer(self.info, cache_dir=self.root)
        self.assertEqual(tokenizer.init_kwargs["_commit_hash"], prompts.REVISION)
        load.assert_called_once_with(prompts.MODEL, revision=prompts.REVISION, local_files_only=True,
                                     trust_remote_code=False, cache_dir=self.root)
        self.assertEqual({filename for _, filename, _ in self.hub_calls}, {"tokenizer_config.json", "chat_template.jinja", "tokenizer.json"})
        self.assertTrue(all(repo == prompts.MODEL and kwargs == {"revision": prompts.REVISION, "local_files_only": True,
                                                                "cache_dir": self.root} for repo, _, kwargs in self.hub_calls))

    def test_metadata_hardpins_are_explained_by_frozen_source_manifest_and_bytes(self):
        source = json.loads((FIXTURES / "source.json").read_text())
        self.assertEqual((source["model"], source["revision"]), (prompts.MODEL, prompts.REVISION))
        self.assertEqual(source["files"]["tokenizer_config.json"], prompts._CONFIG_SHA256)
        self.assertEqual(source["files"]["chat_template.jinja"], prompts._TEMPLATE_SHA256)
        for name in ("tokenizer_config.json", "chat_template.jinja"):
            self.assertEqual(hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest(), source["files"][name])

    def test_cached_metadata_or_actual_backend_drift_fails_closed(self):
        with patch("huggingface_hub.hf_hub_download", side_effect=self.cached), \
             patch("transformers.AutoTokenizer.from_pretrained", side_effect=self.from_pretrained) as load:
            config = self.snapshot / "tokenizer_config.json"
            original = config.read_bytes()
            config.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "metadata changed"):
                prompts.load_capacity_tokenizer(self.info, cache_dir=self.root)
            load.assert_not_called()
            config.write_bytes(original)
            value = json.loads((self.snapshot / "tokenizer.json").read_text())
            value["normalizer"] = {"type": "Lowercase"}
            (self.snapshot / "tokenizer.json").write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "backend hash differs"):
                prompts.load_capacity_tokenizer(self.info, cache_dir=self.root)

    def test_wrong_snapshot_and_external_symlink_are_not_immutable_cache_proof(self):
        wrong = self.repository / "snapshots" / ("0" * 40)
        shutil.copytree(self.snapshot, wrong)
        with patch("huggingface_hub.hf_hub_download", side_effect=lambda repo, name, **kwargs: str(wrong / name)), \
             patch("transformers.AutoTokenizer.from_pretrained") as load:
            with self.assertRaisesRegex(ValueError, "immutable"):
                prompts.load_capacity_tokenizer(self.info, cache_dir=self.root)
            load.assert_not_called()
        external = self.root / "outside-tokenizer.json"
        target = self.snapshot / "tokenizer.json"
        external.write_bytes(target.read_bytes())
        target.unlink()
        target.symlink_to(external)
        with patch("huggingface_hub.hf_hub_download", side_effect=self.cached):
            with self.assertRaisesRegex(ValueError, "immutable"):
                prompts.load_capacity_tokenizer(self.info, cache_dir=self.root)

    def test_official_style_internal_blob_symlink_is_accepted(self):
        blobs = self.repository / "blobs"
        blobs.mkdir()
        for path in self.snapshot.iterdir():
            blob = blobs / hashlib.sha256(path.read_bytes()).hexdigest()
            path.rename(blob)
            path.symlink_to(blob)
        with patch("huggingface_hub.hf_hub_download", side_effect=self.cached), \
             patch("transformers.AutoTokenizer.from_pretrained", side_effect=self.from_pretrained):
            self.assertEqual(prompts.load_capacity_tokenizer(self.info, cache_dir=self.root).init_kwargs["_commit_hash"], prompts.REVISION)

    def test_local_cache_miss_has_no_download_or_alternate_loader_fallback(self):
        from huggingface_hub.errors import LocalEntryNotFoundError

        with patch("huggingface_hub.hf_hub_download", side_effect=LocalEntryNotFoundError("No pinned tokenizer already cached")) as hub, \
             patch("transformers.AutoTokenizer.from_pretrained") as load:
            with self.assertRaises(LocalEntryNotFoundError):
                prompts.load_capacity_tokenizer(self.info, cache_dir=self.root)
        self.assertEqual(hub.call_count, 1)
        self.assertIs(hub.call_args.kwargs["local_files_only"], True)
        load.assert_not_called()

    def test_wrong_loaded_private_commit_is_rejected_despite_valid_snapshot_paths(self):
        def wrong(*args, **kwargs):
            tokenizer = self.from_pretrained(*args, **kwargs)
            tokenizer.init_kwargs["_commit_hash"] = "0" * 40
            return tokenizer
        with patch("huggingface_hub.hf_hub_download", side_effect=self.cached), \
             patch("transformers.AutoTokenizer.from_pretrained", side_effect=wrong):
            with self.assertRaisesRegex(ValueError, "different immutable revision"):
                prompts.load_capacity_tokenizer(self.info, cache_dir=self.root)


if __name__ == "__main__":
    unittest.main()
