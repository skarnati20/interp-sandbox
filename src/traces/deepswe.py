from __future__ import annotations

import gzip
import numpy as np
import pandas as pd

import json
from pathlib import Path
from typing import Iterator, List, Optional
from huggingface_hub import snapshot_download
import pyarrow.parquet as pq

from .base import BaseTraceAdapter, Message, TurnStep, Trajectory


class DeepSWETraces(BaseTraceAdapter):
    """
    Replaying Jacob's DeepSWE activations captured with Qwen4-35B-A3B
    """
    def __init__(
        self,
        dataset_path: str = "jd06/DeepSWE-Qwen4-35B-A3B-Replays",
        cache_dir: Optional[str | Path] = "/tmp/deepswe_trajectories",
    ):
        super().__init__(dataset_name_or_path=dataset_path)
        self.cache_dir = cache_dir

    def load_raw_dataset(self) -> Iterator[dict]:
        download_dir = snapshot_download(
            repo_id=self.dataset_name_or_path,
            repo_type="dataset",
            local_dir=self.cache_dir,
            allow_patterns=["run_summary.parquet", "rollout-*.json.gz"],
        )
        path = Path(download_dir)
        summary = pq.read_table(path / "run_summary.parquet").to_pandas()
        for _, row in summary.iterrows():
            with gzip.open(path / row["conversation_path"], "rt") as f:
                rec = json.load(f)
            rec["task_idx"] = int(row["task_number"])
            rec["model_name"] = row["model_name"]
            yield rec

    def parse_record(self, raw_record: dict) -> Trajectory:
        task_id = raw_record.get("task_id", "")
        label = raw_record.get("success", 0)

        history: List[Message] = []
        turns: List[TurnStep] = []

        for msg in raw_record.get("messages", []):
            role = (msg.get("role") or "").lower().strip()
            if role == "exit":
                continue

            if role == "assistant":
                parts: List[str] = []
                if msg.get("reasoning"):
                    parts.append(str(msg["reasoning"]).strip())
                if msg.get("content"):
                    parts.append(str(msg["content"]).strip())
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    parts.append(f"{fn.get('name', '')}({fn.get('arguments', '')})")
                content = "\n\n".join(p for p in parts if p)
                history.append(Message(role="assistant", content=content))
                turns.append(TurnStep(turn_idx=len(turns), messages=list(history)))
            else:
                history.append(
                    Message(
                        role=role or "user",
                        content=msg.get("content") or "",
                        tool_call_id=msg.get("tool_call_id"),
                    )
                )

        metadata = {
            "task_idx": raw_record.get("task_idx", raw_record.get("task_number")),
            "episode_id": raw_record.get("episode_id"),
            "model_name": raw_record.get("model_name"),
            "success": raw_record.get("success"),
            "rollout_k": raw_record.get("rollout_k"),
            "probe_split": raw_record.get("probe_split"),
            "outcome": raw_record.get("outcome"),
        }
        metadata = {k: v for k, v in metadata.items() if v is not None}

        return Trajectory(
            task_id=task_id,
            source_dataset=self.dataset_name_or_path,
            label=label,
            turns=turns,
            metadata=metadata,
        )
