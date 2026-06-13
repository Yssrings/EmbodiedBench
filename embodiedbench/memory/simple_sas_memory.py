import json
import os
import uuid
from typing import Any, Dict, List, Optional

import numpy as np

from embodiedbench.main import logger
from embodiedbench.planner.planner_utils import local_image_to_data_url


MEMORY_VERSION = "sas_mau_v1_3"
PROGRESS_DELTAS = [
    "better",
    "worse",
    "as bad as before",
    "as good as before",
    "not sure",
]


TRANSITION_SCHEMA = {
    "type": "object",
    "properties": {
        "action_name": {"type": "string"},
        "old_env_state_description": {"type": "string"},
        "new_env_state_description": {"type": "string"},
        "old_obj_description": {"type": "string"},
        "new_obj_description": {"type": "string"},
        "progress_delta": {"type": "string", "enum": PROGRESS_DELTAS},
    },
    "required": [
        "action_name",
        "old_env_state_description",
        "new_env_state_description",
        "old_obj_description",
        "new_obj_description",
        "progress_delta",
    ],
    "additionalProperties": False,
}


class TransformersCLIPEmbedder:
    """Lazy CLIP image embedder backed by transformers."""

    def __init__(self, model_name: str, device: Optional[str] = None):
        self.model_name = model_name
        self.device = device or "cpu"
        self._torch = None
        self._processor = None
        self._model = None

    def _load(self):
        if self._model is not None:
            return

        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor

            self._torch = torch
            self._processor = CLIPProcessor.from_pretrained(self.model_name)
            self._model = CLIPModel.from_pretrained(self.model_name).to(self.device)
            self._model.eval()
        except Exception as e:
            raise RuntimeError(
                f"Failed to load CLIP model '{self.model_name}' for SAS memory."
            ) from e

    def encode_image(self, image_path: str) -> np.ndarray:
        self._load()
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        inputs = self._processor(images=image, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self._torch.no_grad():
            features = self._model.get_image_features(**inputs)
            features = features / features.norm(dim=-1, keepdim=True)
        return features[0].detach().cpu().numpy().astype(np.float32)


class SimpleSASMemory:
    """Minimal event-triggered SAS memory for EB-Nav."""

    def __init__(
        self,
        memory_dir: str,
        config: Optional[Dict[str, Any]] = None,
        state_model: Any = None,
        embedder: Any = None,
        state_describer: Any = None,
    ):
        self.config = config or {}
        self.memory_dir = memory_dir
        self.hot_path = os.path.join(memory_dir, "hot_mau.jsonl")
        self.debug_path = os.path.join(
            memory_dir,
            self.config.get("debug_log") or "state_updates.jsonl",
        )
        self.retrieval_log_path = os.path.join(
            memory_dir,
            self.config.get("retrieval_log") or "retrieval.jsonl",
        )
        self.state_model = state_model
        self.state_describer = state_describer

        self.visual_delta_threshold = float(
            self.config.get("visual_delta_threshold", 0.03)
        )
        self.retrieve_similarity_threshold = float(
            self.config.get("retrieve_similarity_threshold", 0.965)
        )
        self.retrieve_top_k = int(self.config.get("retrieve_top_k", 5))
        self.memory_prompt_max_chars = int(
            self.config.get("memory_prompt_max_chars", 1200)
        )
        self.memory_prompt_max_field_chars = int(
            self.config.get("memory_prompt_max_field_chars", 120)
        )
        self._retrieval_count = 0

        clip_model = self.config.get("clip_model") or "openai/clip-vit-base-patch32"
        clip_device = self.config.get("clip_device")
        self.embedder = embedder or TransformersCLIPEmbedder(clip_model, clip_device)

        self.records: List[Dict[str, Any]] = []
        self._index_embeddings: Optional[np.ndarray] = None
        self.current_state: Optional[Dict[str, Any]] = None
        self.instruction = ""
        self.episode_id = None

        os.makedirs(self.memory_dir, exist_ok=True)
        self._load_records()

    def start_episode(self, instruction: str, image_path: Any, episode_id: Any = None):
        primary_image_path = self._primary_image_path(image_path)
        self.instruction = instruction
        self.episode_id = episode_id
        embedding = self._embed_image(primary_image_path)
        self.current_state = self._make_current_state(
            image_path=primary_image_path,
            embedding=embedding,
            state={
                "env_state_description": "",
                "obj_description": "",
                "progress_delta": "not sure",
            },
            step=0,
        )
        self._append_debug_record(
            {
                "event": "start_episode",
                "episode_id": self.episode_id,
                "step": 0,
                "instruction": self.instruction,
                "image_path": primary_image_path,
                "env_state_description": "",
                "obj_description": "",
                "progress_delta": "not sure",
                "visual_delta": None,
                "visual_delta_threshold": self.visual_delta_threshold,
                "stored_mau": False,
            }
        )

    def build_retrieved_memory_prompt(self) -> str:
        if self.current_state is None:
            return ""
        matches = self.retrieve(self.current_state["embedding"])
        self._append_retrieval_record(matches)
        return self.format_memory_prompt(matches)

    def retrieve(self, query_embedding: Any) -> List[Dict[str, Any]]:
        if self._index_embeddings is None or not len(self.records):
            return []

        query = self._normalize(query_embedding)
        if query is None or query.shape[-1] != self._index_embeddings.shape[-1]:
            return []

        similarities = self._index_embeddings @ query
        ordered = np.argsort(-similarities)
        matches = []
        for idx in ordered:
            similarity = float(similarities[idx])
            if similarity < self.retrieve_similarity_threshold:
                continue
            record = dict(self.records[int(idx)])
            record["similarity"] = similarity
            matches.append(record)
            if len(matches) >= self.retrieve_top_k:
                break
        return matches

    def format_memory_prompt(self, records: List[Dict[str, Any]]) -> str:
        if not records:
            return ""

        lines = [
            "Retrieved past experiences from visually similar observations:",
            "These are previous similar experiences, not necessarily earlier steps in the current trajectory.",
            "Each memory records what action was taken in a similar visual state and how task progress changed afterward.",
            "Use progress_delta as evidence: imitate actions with progress_delta='better'; avoid preferring actions with progress_delta='worse' or 'as bad as before'; treat 'as good as before' and 'not sure' as weak evidence.",
            "Use these memories only as reference. The current observation and human instruction have priority.",
        ]
        current_text = "\n".join(lines)
        for idx, record in enumerate(records, start=1):
            item = self._format_memory_item(idx, record)
            candidate = f"{current_text}\n{item}"
            if (
                len(candidate) > self.memory_prompt_max_chars
                and len(lines) > 2
            ):
                break
            if len(candidate) > self.memory_prompt_max_chars:
                remaining = max(
                    0,
                    self.memory_prompt_max_chars - len(current_text) - 1,
                )
                if remaining <= 0:
                    break
                item = self._shorten(item, remaining)
                candidate = f"{current_text}\n{item}"
            lines.append(item)
            current_text = candidate
        return current_text

    def _format_memory_item(self, idx: int, record: Dict[str, Any]) -> str:
        action = (
            f"id {record.get('action_id')}, "
            f"{self._shorten(record.get('action_name'), 60)}"
        )
        progress = self._shorten(record.get("progress_delta"), 40)
        before_env = self._shorten(
            record.get("old_env_state_description") or "",
            self.memory_prompt_max_field_chars,
        )
        before_obj = self._shorten(
            record.get("old_obj_description") or "",
            self.memory_prompt_max_field_chars,
        )
        after_env = self._shorten(
            record.get("new_env_state_description") or "",
            self.memory_prompt_max_field_chars,
        )
        after_obj = self._shorten(
            record.get("new_obj_description") or "",
            self.memory_prompt_max_field_chars,
        )
        parts = [
            f"{idx}. Similar transition",
            f"Action: {action}",
            f"Before env: {before_env}",
            f"Before object: {before_obj}",
            f"After env: {after_env}",
            f"After object: {after_obj}",
            f"Progress: {progress}",
        ]
        return " | ".join(parts)

    def observe_transition(
        self,
        action_id: Any,
        action_name: str,
        new_image_path: Any,
        info: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        if self.current_state is None:
            return None

        info = info or {}
        primary_image_path = self._primary_image_path(new_image_path)
        new_embedding = self._embed_image(primary_image_path)
        transition = self._describe_transition(
            before_image_path=self.current_state.get("image_path"),
            after_image_path=primary_image_path,
            action_id=action_id,
            action_name=action_name,
        )

        visual_delta = 1.0 - self._cosine(
            self.current_state["embedding"],
            new_embedding,
        )
        step_before = self.current_state.get("step", 0)
        step_after = int(info.get("env_step", step_before + 1))
        triggered_by_visual = visual_delta >= self.visual_delta_threshold
        should_store = triggered_by_visual

        record = None
        if should_store:
            record = self._build_record(
                action_id=action_id,
                action_name=action_name,
                after_image_path=primary_image_path,
                new_embedding=new_embedding,
                transition=transition,
                visual_delta=visual_delta,
                step_before=step_before,
                step_after=step_after,
            )
            self._append_record(record)

        self._append_debug_record(
            {
                "event": "observe_transition",
                "episode_id": self.episode_id,
                "step_before": step_before,
                "step_after": step_after,
                "instruction": self.instruction,
                "before_image_path": self.current_state.get("image_path"),
                "after_image_path": primary_image_path,
                "old_env_state_description": transition.get(
                    "old_env_state_description",
                    "",
                ),
                "new_env_state_description": transition.get(
                    "new_env_state_description",
                    "",
                ),
                "old_obj_description": transition.get("old_obj_description", ""),
                "new_obj_description": transition.get("new_obj_description", ""),
                "progress_delta": transition.get("progress_delta", "not sure"),
                "action_id": self._jsonable(action_id),
                "action_name": transition.get("action_name") or action_name,
                "visual_delta": float(visual_delta),
                "visual_delta_threshold": self.visual_delta_threshold,
                "triggered_by_visual": bool(triggered_by_visual),
                "stored_mau": bool(should_store),
                "mau_id": record.get("mau_id") if record else None,
            }
        )

        self.current_state = self._make_current_state(
            image_path=primary_image_path,
            embedding=new_embedding,
            state={
                "env_state_description": transition.get(
                    "new_env_state_description",
                    "",
                ),
                "obj_description": transition.get("new_obj_description", ""),
                "progress_delta": transition.get("progress_delta", "not sure"),
            },
            step=step_after,
        )
        return record

    def _build_record(
        self,
        action_id,
        action_name,
        after_image_path,
        new_embedding,
        transition,
        visual_delta,
        step_before,
        step_after,
    ):
        before = self.current_state
        transition_action_name = transition.get("action_name") or action_name
        return {
            "mau_id": str(uuid.uuid4()),
            "memory_version": MEMORY_VERSION,
            "episode_id": self.episode_id,
            "step_before": step_before,
            "step_after": step_after,
            "instruction": self.instruction,
            "before_image_path": before.get("image_path"),
            "after_image_path": after_image_path,
            "obs_embedding": self._json_embedding(before["embedding"]),
            "new_obs_embedding": self._json_embedding(new_embedding),
            "action_id": self._jsonable(action_id),
            "action_name": transition_action_name,
            "old_env_state_description": transition.get(
                "old_env_state_description",
                "",
            ),
            "new_env_state_description": transition.get(
                "new_env_state_description",
                "",
            ),
            "old_obj_description": transition.get("old_obj_description", ""),
            "new_obj_description": transition.get("new_obj_description", ""),
            "progress_delta": transition.get("progress_delta", "not sure"),
            "visual_delta": float(visual_delta),
        }

    def _append_record(self, record: Dict[str, Any]):
        record = self._jsonable(record)
        with open(self.hot_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.records.append(record)
        self._rebuild_index()

    def _append_debug_record(self, record: Dict[str, Any]):
        with open(self.debug_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(self._jsonable(record), ensure_ascii=False) + "\n")

    def _append_retrieval_record(self, matches: List[Dict[str, Any]]):
        self._retrieval_count += 1
        current = self.current_state or {}
        compact_matches = []
        for record in matches:
            compact_matches.append(
                {
                    "similarity": record.get("similarity"),
                    "mau_id": record.get("mau_id"),
                    "episode_id": record.get("episode_id"),
                    "step_before": record.get("step_before"),
                    "step_after": record.get("step_after"),
                    "action_id": record.get("action_id"),
                    "action_name": record.get("action_name"),
                    "old_env_state_description": record.get(
                        "old_env_state_description",
                    ),
                    "new_env_state_description": record.get(
                        "new_env_state_description",
                    ),
                    "old_obj_description": record.get("old_obj_description"),
                    "new_obj_description": record.get("new_obj_description"),
                    "progress_delta": record.get("progress_delta"),
                    "visual_delta": record.get("visual_delta"),
                }
            )

        record = {
            "event": "retrieve",
            "retrieval_index": self._retrieval_count,
            "episode_id": self.episode_id,
            "step": current.get("step"),
            "instruction": self.instruction,
            "query_image_path": current.get("image_path"),
            "query_env_state_description": current.get("env_state_description"),
            "query_obj_description": current.get("obj_description"),
            "query_progress_delta": current.get("progress_delta"),
            "num_candidates": len(self.records),
            "num_matches": len(matches),
            "retrieve_similarity_threshold": self.retrieve_similarity_threshold,
            "retrieve_top_k": self.retrieve_top_k,
            "matches": compact_matches,
        }
        with open(self.retrieval_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(self._jsonable(record), ensure_ascii=False) + "\n")

    def _load_records(self):
        if not os.path.exists(self.hot_path):
            self._rebuild_index()
            return

        skipped_legacy = 0
        with open(self.hot_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as e:
                    logger.warning(f"Skipping invalid MAU record: {e}")
                    continue
                if not self._is_v13_record(record):
                    skipped_legacy += 1
                    continue
                record["progress_delta"] = self._clean_progress_delta(
                    record.get("progress_delta")
                )
                self.records.append(record)
        if skipped_legacy:
            logger.warning(
                f"Skipping {skipped_legacy} legacy MAU records without V1.3 "
                "transition descriptions; start a fresh EXP_NAME for clean V1.3 runs."
            )
        self._rebuild_index()

    def _is_v13_record(self, record: Dict[str, Any]) -> bool:
        required = [
            "old_env_state_description",
            "new_env_state_description",
            "old_obj_description",
            "new_obj_description",
            "progress_delta",
        ]
        return all(key in record for key in required)

    def _rebuild_index(self):
        embeddings = []
        kept_records = []
        embedding_dim = None
        for record in self.records:
            embedding = self._normalize(record.get("obs_embedding"))
            if embedding is None:
                continue
            if embedding_dim is None:
                embedding_dim = embedding.shape[-1]
            if embedding.shape[-1] != embedding_dim:
                logger.warning("Skipping MAU record with mismatched embedding dim")
                continue
            embeddings.append(embedding)
            kept_records.append(record)

        self.records = kept_records
        if embeddings:
            self._index_embeddings = np.stack(embeddings).astype(np.float32)
        else:
            self._index_embeddings = None

    def _describe_transition(
        self,
        before_image_path: Optional[str] = None,
        after_image_path: Optional[str] = None,
        action_id: Any = None,
        action_name: Optional[str] = None,
    ):
        if after_image_path is None:
            after_image_path = before_image_path
        if self.state_describer is not None:
            try:
                described = self.state_describer(
                    before_image_path=before_image_path,
                    after_image_path=after_image_path,
                    image_path=after_image_path,
                    instruction=self.instruction,
                    action_id=action_id,
                    action_name=action_name,
                )
            except TypeError:
                described = self.state_describer(
                    image_path=after_image_path,
                    instruction=self.instruction,
                    before_image_path=before_image_path,
                    action_id=action_id,
                    action_name=action_name,
                )
            return self._clean_transition(described, action_name)

        if self.state_model is None:
            return self._default_transition("state model unavailable", action_name)

        messages = self._transition_messages(
            before_image_path=before_image_path,
            after_image_path=after_image_path,
            action_id=action_id,
            action_name=action_name,
        )
        try:
            if hasattr(self.state_model, "respond_json"):
                raw = self.state_model.respond_json(
                    messages,
                    json_schema=TRANSITION_SCHEMA,
                    schema_name="sas_memory_transition",
                )
            else:
                raw = self.state_model.respond(messages)
            return self._clean_transition(self._parse_json(raw), action_name)
        except Exception as e:
            logger.warning(f"Failed to update SAS memory state: {e}")
            return self._default_transition("state update failed", action_name)

    def _transition_messages(
        self,
        before_image_path: Optional[str] = None,
        after_image_path: Optional[str] = None,
        action_id: Any = None,
        action_name: Optional[str] = None,
    ):
        prompt = (
            "You are a strict visual transition annotator for an embodied memory system.\n"
            "Your job is to compare the BEFORE and AFTER images around the action "
            "that was just executed, then output a concise six-field transition "
            "summary for future retrieval.\n\n"

            "You are given:\n"
            "1. The human instruction.\n"
            "2. A BEFORE observation image.\n"
            "3. The action that was just executed.\n"
            "4. An AFTER observation image.\n\n"

            "Target-oriented rules:\n"
            "- Use the human instruction to identify the target object.\n"
            "- Focus target-object descriptions only on the object explicitly mentioned or clearly implied by the instruction.\n"
            "- If the target object is not clearly visible, say that it is not clearly visible instead of describing a similar-looking object as the target.\n\n"

            "Factual recording rules:\n"
            "- Compare the BEFORE and AFTER images carefully and describe only what is visually supported.\n"
            "- Describe the old and new environment state directly from the images.\n"
            "- Describe the old and new target-object state directly from the images.\n"
            "- Do not invent objects, positions, distances, object states, or progress that are not supported by the images.\n"
            "- Do not use or infer any hidden old state. The BEFORE and AFTER images are the only visual evidence.\n"
            "- Do not output navigation advice, manipulation advice, or the next action.\n"
            "- A large visual change alone does not mean task progress. Progress must be useful for completing the instruction.\n"
            "- Be conservative. If the evidence is weak, ambiguous, partially occluded, or based only on a shadow/reflection/texture-like region, use 'not sure' for progress_delta.\n\n"

            "Progress_delta decision procedure:\n"
            "1. First judge whether the target-related task state changed from BEFORE to AFTER.\n"
            "2. If AFTER is clearly more useful for completing the instruction, output 'better'.\n"
            "3. If AFTER is clearly less useful for completing the instruction, output 'worse'.\n"
            "4. If BEFORE and AFTER are both clearly useful and essentially unchanged, output 'as good as before'.\n"
            "5. If BEFORE and AFTER are both clearly not useful and essentially unchanged, output 'as bad as before'.\n"
            "6. If the evidence is ambiguous, conflicting, or too weak, output 'not sure'.\n\n"

            "Progress_delta rules for navigation tasks:\n"
            "- Use 'better' if the target changes from not visible/uncertain to clearly visible, becomes closer, larger, more centered, less occluded, or easier to navigate toward.\n"
            "- Use 'worse' if the target changes from clearly visible to not visible/uncertain, becomes farther, smaller, more occluded, or harder to navigate toward.\n"
            "- Use 'as good as before' if the target is clearly visible in both BEFORE and AFTER, and the AFTER image is not worse for approaching it.\n"
            "- Use 'as bad as before' if the target is not visible or uncertain in both BEFORE and AFTER, and there is no clear evidence of progress toward the target.\n"
            "- Use 'not sure' if the target state is unclear, the object identity is ambiguous, or the visual evidence is insufficient.\n\n"

            "Progress_delta rules for manipulation tasks:\n"
            "- Use 'better' if the action makes the target object more reachable, held, opened, moved toward the goal, placed correctly, or otherwise closer to completing the instruction.\n"
            "- Use 'worse' if the action moves the object away from the goal, loses the object, blocks the object, drops it, closes an object that should be open, or otherwise hurts task completion.\n"
            "- Use 'as good as before' if the target object is already in a useful state in BEFORE and remains useful in AFTER.\n"
            "- Use 'as bad as before' if the target object is absent, unreachable, blocked, not manipulated, or otherwise unhelpful in both BEFORE and AFTER.\n"
            "- Use 'not sure' if the object state or task progress cannot be determined from the images.\n\n"

            "Output only a valid JSON object with exactly these fields:\n"
            "{\n"
            '  "action_name": "...",\n'
            '  "old_env_state_description": "...",\n'
            '  "new_env_state_description": "...",\n'
            '  "old_obj_description": "...",\n'
            '  "new_obj_description": "...",\n'
            '  "progress_delta": "better | worse | as good as before | as bad as before | not sure"\n'
            "}\n\n"

            "Field definitions:\n"
            "- action_name: copy or normalize the action name that was just executed.\n"
            "- old_env_state_description: a concise description of the BEFORE environment image, focusing on task-relevant landmarks, obstacles, and the target area.\n"
            "- new_env_state_description: a concise description of the AFTER environment image, focusing on what changed.\n"
            "- old_obj_description: the target object's visible state/location/relation in the BEFORE image. If it is not clearly visible, say so.\n"
            "- new_obj_description: the target object's visible state/location/relation in the AFTER image. If it is not clearly visible, say so.\n"
            "- progress_delta: exactly one of 'better', 'worse', 'as good as before', 'as bad as before', 'not sure'. "
            "It describes whether the AFTER state is more useful for completing the instruction than the BEFORE state.\n\n"

            f"Human instruction: {self.instruction}\n"
            f"Action just taken: action id {self._jsonable(action_id)}, "
            f"{action_name or 'none'}\n"
        )

        if not before_image_path or not after_image_path:
            raise ValueError("transition annotation requires before and after images")
        before_data_url = local_image_to_data_url(image_path=before_image_path)
        after_data_url = local_image_to_data_url(image_path=after_image_path)
        content = []
        content.extend(
            [
                {"type": "text", "text": "BEFORE observation image:"},
                {"type": "image_url", "image_url": {"url": before_data_url}},
                {"type": "text", "text": "AFTER observation image:"},
                {"type": "image_url", "image_url": {"url": after_data_url}},
                {"type": "text", "text": prompt},
            ]
        )
        return [
            {
                "role": "user",
                "content": content,
            }
        ]

    def _parse_json(self, raw: str) -> Dict[str, Any]:
        cleaned = raw.strip().replace("```json", "").replace("```", "").strip()
        return json.loads(cleaned)

    def _clean_transition(
        self,
        transition: Dict[str, Any],
        fallback_action_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not isinstance(transition, dict):
            return self._default_transition("invalid transition", fallback_action_name)

        return {
            "action_name": str(
                transition.get("action_name")
                or fallback_action_name
                or ""
            ),
            "old_env_state_description": str(
                transition.get("old_env_state_description", "")
            ),
            "new_env_state_description": str(
                transition.get("new_env_state_description", "")
            ),
            "old_obj_description": str(transition.get("old_obj_description", "")),
            "new_obj_description": str(transition.get("new_obj_description", "")),
            "progress_delta": self._clean_progress_delta(
                transition.get("progress_delta", "not sure")
            ),
        }

    def _default_transition(
        self,
        reason: str,
        action_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {
            "action_name": action_name or "",
            "old_env_state_description": reason,
            "new_env_state_description": reason,
            "old_obj_description": "unknown",
            "new_obj_description": "unknown",
            "progress_delta": "not sure",
        }

    def _make_current_state(self, image_path, embedding, state, step):
        return {
            "image_path": image_path,
            "embedding": self._normalize(embedding),
            "step": int(step),
            "env_state_description": str(
                state.get("env_state_description")
                or state.get("new_env_state_description")
                or ""
            ),
            "obj_description": str(
                state.get("obj_description")
                or state.get("new_obj_description")
                or ""
            ),
            "progress_delta": self._clean_progress_delta(
                state.get("progress_delta", "not sure")
            ),
        }

    def _embed_image(self, image_path: str) -> np.ndarray:
        embedding = self._normalize(self.embedder.encode_image(image_path))
        if embedding is None:
            raise RuntimeError(f"Failed to compute CLIP embedding for {image_path}")
        return embedding

    def _primary_image_path(self, image_path: Any) -> str:
        if isinstance(image_path, (list, tuple)):
            if not image_path:
                raise ValueError("empty image path list")
            return str(image_path[0])
        return str(image_path)

    def _cosine(self, left: Any, right: Any) -> float:
        left = self._normalize(left)
        right = self._normalize(right)
        if left is None or right is None or left.shape != right.shape:
            return 0.0
        return float(np.dot(left, right))

    def _normalize(self, embedding: Any) -> Optional[np.ndarray]:
        if embedding is None:
            return None
        arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(arr))
        if norm <= 0:
            return None
        return arr / norm

    def _json_embedding(self, embedding: Any) -> List[float]:
        normalized = self._normalize(embedding)
        if normalized is None:
            return []
        return [float(value) for value in normalized.tolist()]

    def _clean_progress_delta(self, value: Any) -> str:
        delta = " ".join(str(value or "not sure").strip().lower().split())
        delta = delta.replace("_", " ").replace("-", " ")
        delta = " ".join(delta.split())
        aliases = {
            "same": "not sure",
            "not_sure": "not sure",
            "not-sure": "not sure",
            "uncertain": "not sure",
            "unknown": "not sure",
            "as_good_as_before": "as good as before",
            "as-good-as-before": "as good as before",
            "as bad as before": "as bad as before",
            "as_bad_as_before": "as bad as before",
            "as-bad-as-before": "as bad as before",
        }
        delta = aliases.get(delta, delta)
        if delta not in set(PROGRESS_DELTAS):
            return "not sure"
        return delta

    def _format_value(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)
        return str(value)

    def _shorten(self, value: Any, max_chars: int) -> str:
        text = " ".join(self._format_value(value).split())
        if max_chars <= 0:
            return ""
        if len(text) <= max_chars:
            return text
        if max_chars <= 3:
            return text[:max_chars]
        return text[: max_chars - 3].rstrip() + "..."

    def _jsonable(self, value: Any):
        if isinstance(value, dict):
            return {key: self._jsonable(val) for key, val in value.items()}
        if isinstance(value, list):
            return [self._jsonable(item) for item in value]
        if isinstance(value, tuple):
            return [self._jsonable(item) for item in value]
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        return value
