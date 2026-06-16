import json
import os
import tempfile
import unittest

import numpy as np

from embodiedbench.memory.simple_sas_memory import (
    MEMORY_PROMPT_MARKER,
    MEMORY_VERSION,
    SimpleSASMemory,
)


class FakeEmbedder:
    def __init__(self, embeddings):
        self.embeddings = embeddings
        self.calls = []

    def encode_image(self, image_path):
        self.calls.append(image_path)
        return np.asarray(self.embeddings[image_path], dtype=np.float32)


class FailingEmbedder:
    def encode_image(self, image_path):
        raise RuntimeError("clip load failed")


class SimpleSASMemoryTest(unittest.TestCase):
    def _memory(self, tmpdir, embeddings, **config):
        defaults = {
            "visual_delta_threshold": 0.5,
            "retrieve_similarity_threshold": 0.8,
            "retrieve_top_k": 5,
        }
        defaults.update(config)
        embedder = FakeEmbedder(embeddings)
        memory = SimpleSASMemory(
            memory_dir=tmpdir,
            config=defaults,
            embedder=embedder,
        )
        return memory, embedder

    def test_visual_delta_stores_minimal_mau(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem, embedder = self._memory(
                tmpdir,
                embeddings={"before.png": [1, 0], "after.png": [0, 1]},
            )

            mem.start_episode("navigate to the bread", "before.png", episode_id=1)
            record = mem.observe_transition(4, "Rotate right", "after.png", {"env_step": 1})

            self.assertEqual(embedder.calls, ["before.png", "after.png"])
            self.assertIsNotNone(record)
            self.assertEqual(len(mem.records), 1)
            self.assertEqual(record["memory_version"], MEMORY_VERSION)
            self.assertGreaterEqual(record["visual_delta"], 0.5)
            self.assertEqual(
                set(record),
                {
                    "mau_id",
                    "memory_version",
                    "episode_id",
                    "step_before",
                    "step_after",
                    "instruction",
                    "before_image_path",
                    "after_image_path",
                    "obs_embedding",
                    "new_obs_embedding",
                    "action_id",
                    "action_name",
                    "visual_delta",
                },
            )
            self.assertNotIn("progress_delta", record)
            self.assertNotIn("old_env_state_description", record)
            self.assertNotIn("new_env_state_description", record)
            self.assertNotIn("old_obj_description", record)
            self.assertNotIn("new_obj_description", record)

    def test_no_store_without_visual_delta(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem, _ = self._memory(
                tmpdir,
                embeddings={"before.png": [1, 0], "after.png": [1, 0]},
                visual_delta_threshold=0.9,
            )

            mem.start_episode("navigate to the bread", "before.png", episode_id=1)
            record = mem.observe_transition(0, "Move forward", "after.png", {"env_step": 1})

            self.assertIsNone(record)
            self.assertEqual(len(mem.records), 0)

            with open(mem.debug_path, encoding="utf-8") as f:
                debug_records = [json.loads(line) for line in f if line.strip()]
            self.assertEqual(debug_records[1]["event"], "observe_transition")
            self.assertFalse(debug_records[1]["stored_mau"])
            self.assertFalse(debug_records[1]["triggered_by_visual"])
            self.assertIn("visual_delta", debug_records[1])
            self.assertNotIn("progress_delta", debug_records[1])
            self.assertNotIn("state_score_delta", debug_records[1])
            self.assertNotIn("triggered_by_invalid_action", debug_records[1])

    def test_retrieval_returns_top1_context_and_excludes_embeddings(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem, _ = self._memory(
                tmpdir,
                embeddings={
                    "before.png": [1, 0],
                    "after.png": [0, 1],
                    "third.png": [0.99, 0.1],
                },
                visual_delta_threshold=0.001,
            )
            mem.start_episode("navigate to the bread", "before.png", episode_id=1)
            mem.observe_transition(4, "Rotate right", "after.png", {"env_step": 1})
            mem.observe_transition(5, "Move forward", "third.png", {"env_step": 2})

            self.assertEqual(mem.retrieve([-1, 0]), [])
            matches = mem.retrieve([1, 0])
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0]["action_id"], 4)

            context = mem.build_retrieved_memory_context()
            self.assertEqual(context["memory_image_path"], "after.png")
            self.assertIn(MEMORY_PROMPT_MARKER, context["prompt"])
            self.assertIn("action id 4", context["prompt"])
            self.assertIn("Rotate right", context["prompt"])
            self.assertIn("BEFORE state of a past transition", context["prompt"])
            self.assertIn("retrieved AFTER-action memory image", context["prompt"])
            self.assertIn("Infer what visual transition this action caused", context["prompt"])
            self.assertNotIn("embedding", context["prompt"].lower())
            self.assertNotIn("progress", context["prompt"].lower())

    def test_jsonl_reload_keeps_retrieval_working(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem, _ = self._memory(
                tmpdir,
                embeddings={"before.png": [1, 0], "after.png": [0, 1]},
            )
            mem.start_episode("navigate to the bread", "before.png", episode_id=1)
            mem.observe_transition(5, "Rotate left", "after.png", {"env_step": 1})

            reloaded = SimpleSASMemory(
                memory_dir=tmpdir,
                config={
                    "visual_delta_threshold": 0.5,
                    "retrieve_similarity_threshold": 0.8,
                },
                embedder=FakeEmbedder({}),
            )
            matches = reloaded.retrieve([1, 0])

            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0]["action_id"], 5)
            self.assertEqual(matches[0]["memory_version"], MEMORY_VERSION)
            self.assertNotIn("progress_delta", matches[0])

    def test_retrieval_log_records_memory_after_image_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem, _ = self._memory(
                tmpdir,
                embeddings={"before.png": [1, 0], "after.png": [0, 1]},
            )
            mem.start_episode("navigate to the bread", "before.png", episode_id=1)
            mem.observe_transition(4, "Rotate right", "after.png", {"env_step": 1})
            mem.start_episode("navigate to the bread", "before.png", episode_id=1)

            context = mem.build_retrieved_memory_context()

            self.assertEqual(context["memory_image_path"], "after.png")
            with open(mem.retrieval_log_path, encoding="utf-8") as f:
                retrieval_records = [json.loads(line) for line in f if line.strip()]

            self.assertEqual(len(retrieval_records), 1)
            self.assertEqual(retrieval_records[0]["event"], "retrieve")
            self.assertLessEqual(retrieval_records[0]["num_matches"], 1)
            self.assertEqual(retrieval_records[0]["memory_after_image_path"], "after.png")
            self.assertEqual(retrieval_records[0]["matches"][0]["action_id"], 4)

    def test_legacy_records_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            hot_path = os.path.join(tmpdir, "hot_mau.jsonl")
            with open(hot_path, "w", encoding="utf-8") as f:
                f.write(json.dumps({
                    "mau_id": "legacy",
                    "before_image_path": "before.png",
                    "after_image_path": "after.png",
                    "obs_embedding": [1, 0],
                    "new_obs_embedding": [0, 1],
                    "action_id": 0,
                    "action_name": "Move forward",
                    "visual_delta": 1.0,
                    "progress_delta": "better",
                }) + "\n")

            mem = SimpleSASMemory(
                memory_dir=tmpdir,
                config={},
                embedder=FakeEmbedder({}),
            )

            self.assertEqual(mem.records, [])
            self.assertEqual(mem.retrieve([1, 0]), [])

    def test_embedding_failure_is_not_silently_swallowed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = SimpleSASMemory(
                memory_dir=tmpdir,
                config={},
                embedder=FailingEmbedder(),
            )

            with self.assertRaises(RuntimeError):
                mem.start_episode("navigate to the bread", "before.png", episode_id=1)


if __name__ == "__main__":
    unittest.main()
