import os
import tempfile
import unittest

from embodiedbench.memory.simple_sas_memory import MEMORY_PROMPT_MARKER
from embodiedbench.planner.nav_planner import EBNavigationPlanner
from embodiedbench.planner.remote_model import RemoteModel


class NavPlannerVisualMemoryTest(unittest.TestCase):
    def _planner(self):
        return EBNavigationPlanner(
            model_name="Qwen3-VL-4B-Instruct-FP8",
            model_type="remote",
            actions=["Move forward", "Rotate left"],
            system_prompt="Max action {0}. Available actions: {1}. Examples: {2}",
            examples=[],
            n_shot=0,
            language_only=False,
        )

    def _image(self, tmpdir, name, payload):
        path = os.path.join(tmpdir, name)
        with open(path, "wb") as f:
            f.write(payload)
        return path

    def test_memory_context_adds_after_image_and_memory_schema(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            current = self._image(tmpdir, "current.png", b"current-image")
            memory = self._image(tmpdir, "memory.png", b"memory-image")
            planner = self._planner()

            planner.set_memory_context(
                (
                    f"{MEMORY_PROMPT_MARKER}\n"
                    "For a visually similar observation, you previously took "
                    "action id 0, Move forward. The retrieved memory image shows "
                    "the view after that action. Use it as visual reference only."
                ),
                memory,
            )
            prompt = planner.process_prompt("navigate to the bread")
            messages = planner.get_message(current, prompt)

            content = messages[-1]["content"]
            image_items = [item for item in content if item["type"] == "image_url"]
            text = "\n".join(
                item["text"] for item in content if item["type"] == "text"
            )

            self.assertEqual(len(image_items), 2)
            self.assertIn("Current observation image:", text)
            self.assertIn("Retrieved AFTER-action memory image", text)
            self.assertIn("compare it with the current observation", text)
            self.assertIn("memory_visual_state_description", prompt)
            self.assertIn("effect_of_the_remembered_action", prompt)

            schema = planner.model._planning_schema(messages)
            self.assertIn("memory_visual_state_description", schema["properties"])
            self.assertIn("effect_of_the_remembered_action", schema["properties"])
            self.assertIn("memory_visual_state_description", schema["required"])
            self.assertIn("effect_of_the_remembered_action", schema["required"])

    def test_no_memory_keeps_single_image_and_plain_schema(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            current = self._image(tmpdir, "current.png", b"current-image")
            planner = self._planner()

            prompt = planner.process_prompt("navigate to the bread")
            messages = planner.get_message(current, prompt)

            content = messages[-1]["content"]
            image_items = [item for item in content if item["type"] == "image_url"]
            text = "\n".join(
                item["text"] for item in content if item["type"] == "text"
            )

            self.assertEqual(len(image_items), 1)
            self.assertNotIn("Retrieved memory image", text)
            self.assertNotIn("memory_visual_state_description", prompt)
            self.assertNotIn("effect_of_the_remembered_action", prompt)

            schema = planner.model._planning_schema(messages)
            self.assertNotIn("memory_visual_state_description", schema["properties"])
            self.assertNotIn("effect_of_the_remembered_action", schema["properties"])

    def test_remote_memory_marker_switches_vlm_schema(self):
        model = RemoteModel("Qwen3-VL-4B-Instruct-FP8", language_only=False)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"{MEMORY_PROMPT_MARKER}\nUse it."}
                ],
            }
        ]

        schema = model._planning_schema(messages)

        self.assertIn("memory_visual_state_description", schema["properties"])
        self.assertIn("effect_of_the_remembered_action", schema["properties"])


if __name__ == "__main__":
    unittest.main()
