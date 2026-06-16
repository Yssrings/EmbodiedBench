import json
import os
import uuid
from typing import Any, Dict, List, Optional

import numpy as np

from embodiedbench.main import logger


MEMORY_VERSION = "visual_sas_mau_v2"
MEMORY_PROMPT_MARKER = "Retrieved visual memory for reference:"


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
    """CLIP-gated visual SAS memory for EB-Nav."""

    def __init__(
        self,
        memory_dir: str,
        config: Optional[Dict[str, Any]] = None,
        embedder: Any = None,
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

        self.visual_delta_threshold = float(
            self.config.get("visual_delta_threshold", 0.03)
        )
        self.retrieve_similarity_threshold = float(
            self.config.get("retrieve_similarity_threshold", 0.965)
        )
        self.retrieve_top_k = 1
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
            step=0,
        )
        self._append_debug_record(
            {
                "event": "start_episode",
                "episode_id": self.episode_id,
                "step": 0,
                "instruction": self.instruction,
                "image_path": primary_image_path,
                "visual_delta": None,
                "visual_delta_threshold": self.visual_delta_threshold,
                "stored_mau": False,
            }
        )

    def build_retrieved_memory_context(self) -> Dict[str, Any]:
        if self.current_state is None:
            return {"prompt": "", "memory_image_path": None}
        matches = self.retrieve(self.current_state["embedding"])
        self._append_retrieval_record(matches)
        if not matches:
            return {"prompt": "", "memory_image_path": None}
        match = matches[0]
        return {
            "prompt": self.format_memory_prompt(match),
            "memory_image_path": match.get("after_image_path"),
        }

    def retrieve(self, query_embedding: Any) -> List[Dict[str, Any]]:
        if self._index_embeddings is None or not len(self.records):
            return []

        query = self._normalize(query_embedding)
        if query is None or query.shape[-1] != self._index_embeddings.shape[-1]:
            return []

        similarities = self._index_embeddings @ query
        best_idx = int(np.argmax(similarities))
        similarity = float(similarities[best_idx])
        if similarity < self.retrieve_similarity_threshold:
            return []
        record = dict(self.records[best_idx])
        record["similarity"] = similarity
        return [record]

    def format_memory_prompt(self, record: Dict[str, Any]) -> str:
        if not record:
            return ""
        action = (
            f"action id {record.get('action_id')}, "
            f"{self._shorten(record.get('action_name'), 80)}"
        )
        return (
            f"{MEMORY_PROMPT_MARKER}\n"
            "The current observation is visually similar to the BEFORE state "
            "of a past transition. "
            f"In that past transition, you previously took {action}. "
            "The retrieved memory image is the AFTER state of that action, "
            "not a separate goal image. Compare the current observation image "
            "with the retrieved AFTER-action memory image. Infer what visual "
            "transition this action caused: camera movement, whether the target "
            "became larger or smaller, appeared or disappeared, became closer "
            "or farther. A small visual change does not mean the action is "
            "redundant; navigation actions can have small magnitude. Only make "
            "a positive or negative judgment when the action clearly moves "
            "closer to or farther from the instruction target. Positive "
            "evidence: target changes from invisible to visible, becomes "
            "clearly closer, larger, more centered, or clearer. Negative "
            "evidence: target changes from visible to invisible, becomes "
            "clearly farther, smaller, less centered, more partial, or blurrier. "
            "If the effect on the target is unclear, keep the memory evaluation "
            "neutral. Do not evaluate exploration value or add extra analysis. "
            "The remembered action is from the navigation action set only; do "
            "not invent manipulation actions such as opening containers, picking "
            "up objects, or placing objects. "
            "Use this transition evidence when choosing the next navigation "
            "action."
        )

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
        visual_delta = 1.0 - self._cosine(
            self.current_state["embedding"],
            new_embedding,
        )
        step_before = self.current_state.get("step", 0)
        step_after = int(info.get("env_step", step_before + 1))
        triggered_by_visual = visual_delta >= self.visual_delta_threshold

        record = None
        if triggered_by_visual:
            record = self._build_record(
                action_id=action_id,
                action_name=action_name,
                after_image_path=primary_image_path,
                new_embedding=new_embedding,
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
                "action_id": self._jsonable(action_id),
                "action_name": action_name,
                "visual_delta": float(visual_delta),
                "visual_delta_threshold": self.visual_delta_threshold,
                "triggered_by_visual": bool(triggered_by_visual),
                "stored_mau": bool(triggered_by_visual),
                "mau_id": record.get("mau_id") if record else None,
            }
        )

        self.current_state = self._make_current_state(
            image_path=primary_image_path,
            embedding=new_embedding,
            step=step_after,
        )
        return record

    def _build_record(
        self,
        action_id,
        action_name,
        after_image_path,
        new_embedding,
        visual_delta,
        step_before,
        step_after,
    ):
        before = self.current_state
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
            "action_name": action_name,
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
        match = matches[0] if matches else {}
        record = {
            "event": "retrieve",
            "retrieval_index": self._retrieval_count,
            "episode_id": self.episode_id,
            "step": current.get("step"),
            "instruction": self.instruction,
            "query_image_path": current.get("image_path"),
            "num_candidates": len(self.records),
            "num_matches": len(matches),
            "retrieve_similarity_threshold": self.retrieve_similarity_threshold,
            "retrieve_top_k": self.retrieve_top_k,
            "memory_after_image_path": match.get("after_image_path"),
            "matches": [
                {
                    "similarity": match.get("similarity"),
                    "mau_id": match.get("mau_id"),
                    "episode_id": match.get("episode_id"),
                    "step_before": match.get("step_before"),
                    "step_after": match.get("step_after"),
                    "action_id": match.get("action_id"),
                    "action_name": match.get("action_name"),
                    "after_image_path": match.get("after_image_path"),
                    "visual_delta": match.get("visual_delta"),
                }
            ]
            if match
            else [],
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
                if not self._is_v2_record(record):
                    skipped_legacy += 1
                    continue
                self.records.append(record)
        if skipped_legacy:
            logger.warning(
                f"Skipping {skipped_legacy} legacy MAU records without V2 "
                "visual transition fields; start a fresh EXP_NAME for clean V2 runs."
            )
        self._rebuild_index()

    def _is_v2_record(self, record: Dict[str, Any]) -> bool:
        required = [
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
        ]
        forbidden = [
            "progress_delta",
            "old_env_state_description",
            "new_env_state_description",
            "old_obj_description",
            "new_obj_description",
        ]
        return (
            all(key in record for key in required)
            and record.get("memory_version") == MEMORY_VERSION
            and not any(key in record for key in forbidden)
        )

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

    def _make_current_state(self, image_path, embedding, step):
        return {
            "image_path": image_path,
            "embedding": self._normalize(embedding),
            "step": int(step),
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
