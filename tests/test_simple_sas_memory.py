import json
import tempfile
import unittest

import numpy as np

from embodiedbench.memory.simple_sas_memory import SimpleSASMemory


class FakeEmbedder:
    def __init__(self, embeddings):
        self.embeddings = embeddings

    def encode_image(self, image_path):
        return np.asarray(self.embeddings[image_path], dtype=np.float32)


class FailingEmbedder:
    def encode_image(self, image_path):
        raise RuntimeError("clip load failed")


class FakeStateDescriber:
    def __init__(self, transitions):
        self.transitions = transitions
        self.instructions = []
        self.calls = []

    def __call__(
        self,
        before_image_path=None,
        after_image_path=None,
        image_path=None,
        instruction=None,
        action_id=None,
        action_name=None,
    ):
        self.instructions.append(instruction)
        self.calls.append(
            {
                "image_path": image_path,
                "before_image_path": before_image_path,
                "after_image_path": after_image_path,
                "action_id": action_id,
                "action_name": action_name,
            }
        )
        return self.transitions[after_image_path or image_path]


class SimpleSASMemoryTest(unittest.TestCase):
    def _memory(self, tmpdir, embeddings, states, **config):
        defaults = {
            "visual_delta_threshold": 0.5,
            "retrieve_similarity_threshold": 0.8,
            "retrieve_top_k": 5,
        }
        defaults.update(config)
        return SimpleSASMemory(
            memory_dir=tmpdir,
            config=defaults,
            embedder=FakeEmbedder(embeddings),
            state_describer=FakeStateDescriber(states),
        )

    def test_visual_delta_stores_mau(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = self._memory(
                tmpdir,
                embeddings={"before.png": [1, 0], "after.png": [0, 1]},
                states={
                    "after.png": self._transition("after", "better"),
                },
            )

            mem.start_episode("navigate to the bread", "before.png", episode_id=1)
            record = mem.observe_transition(4, "Rotate right", "after.png", {"env_step": 1})

            self.assertIsNotNone(record)
            self.assertEqual(len(mem.records), 1)
            self.assertGreaterEqual(record["visual_delta"], 0.5)

    def test_progress_delta_does_not_store_mau_without_visual_delta(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = self._memory(
                tmpdir,
                embeddings={"before.png": [1, 0], "after.png": [1, 0]},
                states={
                    "after.png": self._transition("after", "better"),
                },
                visual_delta_threshold=0.9,
            )

            mem.start_episode("navigate to the bread", "before.png", episode_id=1)
            record = mem.observe_transition(0, "Move forward", "after.png", {"env_step": 1})

            self.assertIsNone(record)
            self.assertEqual(len(mem.records), 0)

    def test_invalid_action_does_not_store_mau_without_visual_delta(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = self._memory(
                tmpdir,
                embeddings={"before.png": [1, 0], "after.png": [1, 0]},
                states={
                    "after.png": self._transition(
                        "after caption",
                        "as good as before",
                    ),
                },
                visual_delta_threshold=0.9,
            )

            mem.start_episode("navigate to the bread", "before.png", episode_id=1)
            record = mem.observe_transition(
                0,
                "Move forward",
                "after.png",
                {
                    "env_step": 1,
                    "last_action_success": False,
                    "env_feedback": (
                        "Last action MoveAhead is invalid. Wall is blocking Agent 0."
                    ),
                },
            )

            self.assertIsNone(record)
            self.assertEqual(len(mem.records), 0)

            with open(mem.debug_path, encoding="utf-8") as f:
                debug_records = [json.loads(line) for line in f if line.strip()]
            self.assertFalse(debug_records[1]["triggered_by_visual"])
            self.assertNotIn("triggered_by_invalid_action", debug_records[1])

    def test_retrieval_threshold_and_prompt_exclude_embeddings(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = self._memory(
                tmpdir,
                embeddings={"before.png": [1, 0], "after.png": [0, 1]},
                states={
                    "after.png": self._transition("after caption", "worse"),
                },
            )
            mem.start_episode("navigate to the bread", "before.png", episode_id=1)
            mem.observe_transition(4, "Rotate right", "after.png", {"env_step": 1})

            self.assertEqual(mem.retrieve([0.79, 0.61]), [])
            matches = mem.retrieve([1, 0])
            self.assertEqual(len(matches), 1)

            prompt = mem.format_memory_prompt(matches)
            self.assertIn("Retrieved memories for reference:", prompt)
            self.assertIn("visually similar observation", prompt)
            self.assertIn("Rotate right", prompt)
            self.assertIn("Before env:", prompt)
            self.assertIn("After object:", prompt)
            self.assertIn("Progress: worse", prompt)
            self.assertNotIn("embedding", prompt.lower())

    def test_jsonl_reload_keeps_retrieval_working(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = self._memory(
                tmpdir,
                embeddings={"before.png": [1, 0], "after.png": [0, 1]},
                states={
                    "after.png": self._transition(
                        "after caption",
                        "as good as before",
                    ),
                },
            )
            mem.start_episode("navigate to the bread", "before.png", episode_id=1)
            mem.observe_transition(5, "Rotate left", "after.png", {"env_step": 1})

            reloaded = self._memory(
                tmpdir,
                embeddings={},
                states={},
            )
            matches = reloaded.retrieve([1, 0])

            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0]["action_id"], 5)
            self.assertEqual(matches[0]["progress_delta"], "as good as before")

    def test_debug_log_records_unstored_transition(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = self._memory(
                tmpdir,
                embeddings={"before.png": [1, 0], "after.png": [0.99, 0.01]},
                states={
                    "after.png": self._transition("after caption", "better"),
                },
                visual_delta_threshold=0.9,
            )

            mem.start_episode("navigate to the bread", "before.png", episode_id=1)
            record = mem.observe_transition(
                0,
                "Move forward",
                "after.png",
                {"env_step": 1},
            )

            self.assertIsNone(record)
            with open(mem.debug_path, encoding="utf-8") as f:
                debug_records = [json.loads(line) for line in f if line.strip()]

            self.assertEqual(len(debug_records), 2)
            self.assertEqual(debug_records[0]["event"], "start_episode")
            self.assertEqual(debug_records[1]["event"], "observe_transition")
            self.assertFalse(debug_records[1]["stored_mau"])
            self.assertIn("visual_delta", debug_records[1])
            self.assertEqual(debug_records[1]["progress_delta"], "better")
            self.assertNotIn("state_score_delta", debug_records[1])
            self.assertNotIn("triggered_by_invalid_action", debug_records[1])

    def test_retrieval_log_records_plan_time_matches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = self._memory(
                tmpdir,
                embeddings={"before.png": [1, 0], "after.png": [0.99, 0.1]},
                states={
                    "after.png": self._transition("after caption", "better"),
                },
                visual_delta_threshold=0.001,
            )
            mem.start_episode("navigate to the bread", "before.png", episode_id=1)
            mem.observe_transition(4, "Rotate right", "after.png", {"env_step": 1})

            prompt = mem.build_retrieved_memory_prompt()

            self.assertIn("Retrieved memories for reference:", prompt)
            with open(mem.retrieval_log_path, encoding="utf-8") as f:
                retrieval_records = [json.loads(line) for line in f if line.strip()]

            self.assertEqual(len(retrieval_records), 1)
            self.assertEqual(retrieval_records[0]["event"], "retrieve")
            self.assertEqual(retrieval_records[0]["num_matches"], 1)
            self.assertEqual(retrieval_records[0]["matches"][0]["action_id"], 4)

    def test_memory_prompt_respects_char_budget(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = self._memory(
                tmpdir,
                embeddings={
                    "before.png": [1, 0],
                    "after.png": [0.99, 0.1],
                    "third.png": [0.98, 0.2],
                },
                states={
                    "after.png": self._transition("after caption " * 20, "worse"),
                    "third.png": self._transition("third caption " * 20, "worse"),
                },
                visual_delta_threshold=0.001,
                memory_prompt_max_chars=520,
                memory_prompt_max_field_chars=40,
            )
            mem.start_episode("navigate to the bread", "before.png", episode_id=1)
            mem.observe_transition(4, "Rotate right", "after.png", {"env_step": 1})
            mem.observe_transition(5, "Rotate left", "third.png", {"env_step": 2})

            prompt = mem.format_memory_prompt(mem.retrieve([1, 0]))

            self.assertLessEqual(len(prompt), 520)
            self.assertIn("Retrieved memories for reference:", prompt)

    def test_start_episode_does_not_call_state_describer(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            describer = FakeStateDescriber({})
            mem = SimpleSASMemory(
                memory_dir=tmpdir,
                config={},
                embedder=FakeEmbedder({"before.png": [1, 0]}),
                state_describer=describer,
            )

            mem.start_episode("navigate to the bread", "before.png", episode_id=1)

            self.assertEqual(describer.instructions, [])
            self.assertEqual(describer.calls, [])

    def test_transition_state_describer_gets_before_after_and_action(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            describer = FakeStateDescriber(
                {
                    "after.png": self._transition("after caption", "better"),
                }
            )
            mem = SimpleSASMemory(
                memory_dir=tmpdir,
                config={"visual_delta_threshold": 0.5},
                embedder=FakeEmbedder(
                    {"before.png": [1, 0], "after.png": [0, 1]},
                ),
                state_describer=describer,
            )

            mem.start_episode("navigate to the bread", "before.png", episode_id=1)
            mem.observe_transition(0, "Move forward", "after.png", {"env_step": 1})

            self.assertEqual(describer.instructions, ["navigate to the bread"])
            self.assertEqual(describer.calls[0]["image_path"], "after.png")
            self.assertEqual(describer.calls[0]["before_image_path"], "before.png")
            self.assertEqual(describer.calls[0]["after_image_path"], "after.png")
            self.assertEqual(describer.calls[0]["action_id"], 0)
            self.assertEqual(describer.calls[0]["action_name"], "Move forward")

    def test_progress_delta_aliases_are_normalized(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = self._memory(
                tmpdir,
                embeddings={"before.png": [1, 0], "after.png": [0, 1]},
                states={
                    "after.png": self._transition(
                        "after caption",
                        "as_bad_as_before",
                    ),
                },
            )

            mem.start_episode("navigate to the bread", "before.png", episode_id=1)
            record = mem.observe_transition(5, "Rotate left", "after.png", {"env_step": 1})

            self.assertEqual(mem.current_state["progress_delta"], "as bad as before")
            self.assertEqual(record["progress_delta"], "as bad as before")

    def test_embedding_failure_is_not_silently_swallowed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = SimpleSASMemory(
                memory_dir=tmpdir,
                config={},
                embedder=FailingEmbedder(),
                state_describer=FakeStateDescriber({}),
            )

            with self.assertRaises(RuntimeError):
                mem.start_episode("navigate to the bread", "before.png", episode_id=1)

    def _transition(self, description, progress_delta="not sure"):
        return {
            "action_name": "",
            "old_env_state_description": f"old env {description}",
            "new_env_state_description": f"new env {description}",
            "old_obj_description": f"old object {description}",
            "new_obj_description": f"new object {description}",
            "progress_delta": progress_delta,
        }


if __name__ == "__main__":
    unittest.main()
