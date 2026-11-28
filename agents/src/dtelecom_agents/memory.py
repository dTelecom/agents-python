"""Optional local semantic memory. The embedding model loads only for a memory-enabled app."""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import struct
import uuid
from collections.abc import Sequence
from contextlib import aclosing
from dataclasses import dataclass
from pathlib import Path

from .types import LLMChatOptions, LLMPlugin


class Embedder:
    """Quantized MiniLM embeddings with mean pooling over unmasked tokens."""

    dimensions = 384
    revision = "751bff37182d3f1213fa05d7196b954e230abad9"

    def __init__(self, model_dir: str | Path | None = None):
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self._model = self._tokenizer = None
        self._lock = asyncio.Lock()

    def _load(self):
        from onnxruntime import InferenceSession, SessionOptions
        from tokenizers import Tokenizer

        if self.model_dir is None:
            from huggingface_hub import snapshot_download

            self.model_dir = Path(
                snapshot_download(
                    "Xenova/all-MiniLM-L6-v2",
                    revision=self.revision,
                    allow_patterns=["tokenizer.json", "onnx/model_quantized.onnx"],
                )
            )
        tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        tokenizer.enable_padding()
        tokenizer.enable_truncation(max_length=256)
        options = SessionOptions()
        options.intra_op_num_threads = 1
        session = InferenceSession(
            str(self.model_dir / "onnx/model_quantized.onnx"),
            options,
            providers=["CPUExecutionProvider"],
        )
        self._model, self._tokenizer = session, tokenizer

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        import numpy as np

        if self._model is None:
            self._load()
        encodings = self._tokenizer.encode_batch(list(texts))
        arrays = {}
        for name, key in (
            ("input_ids", "ids"),
            ("attention_mask", "attention_mask"),
            ("token_type_ids", "type_ids"),
        ):
            arrays[name] = np.array(
                [getattr(e, key) for e in encodings], dtype=np.int64
            )
        features = self._model.run(
            None, {i.name: arrays[i.name] for i in self._model.get_inputs()}
        )[0]
        mask = arrays["attention_mask"].astype(features.dtype)[:, :, None]
        pooled = (features * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
        return (
            pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)
        ).tolist()

    async def embed(self, text: str) -> list[float]:
        return (await self.embed_batch([text]))[0]

    async def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        async with self._lock:
            return await asyncio.to_thread(self._encode, texts)


@dataclass(frozen=True)
class SearchResult:
    text: str
    speaker: str
    session_id: str
    score: float


class MemoryStore:
    def __init__(self, db_path: str | Path):
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(db_path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY, scope TEXT NOT NULL, participants TEXT NOT NULL DEFAULT '[]',
                summary TEXT, vector BLOB
            );
            CREATE TABLE IF NOT EXISTS turns (
                session_id TEXT NOT NULL REFERENCES sessions(id), speaker TEXT NOT NULL,
                text TEXT NOT NULL, is_agent INTEGER NOT NULL, vector BLOB NOT NULL
            );
            CREATE INDEX IF NOT EXISTS turns_by_session ON turns(session_id);
            CREATE INDEX IF NOT EXISTS sessions_by_scope ON sessions(scope);
        """)

    def start_session(self, scope: str) -> str:
        session_id = str(uuid.uuid4())
        with self.db:
            self.db.execute(
                "INSERT INTO sessions(id,scope) VALUES (?,?)", (session_id, scope)
            )
        return session_id

    def add_turn(
        self,
        session: str,
        speaker: str,
        text: str,
        is_agent: bool,
        vector: Sequence[float],
    ) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO turns VALUES(?,?,?,?,?)",
                (
                    session,
                    speaker,
                    text,
                    is_agent,
                    struct.pack(f"<{len(vector)}f", *vector),
                ),
            )

    def finish(
        self,
        session: str,
        participants: set[str],
        summary: str,
        vector: Sequence[float],
    ) -> None:
        with self.db:
            self.db.execute(
                "UPDATE sessions SET participants=?,summary=?,vector=? WHERE id=?",
                (
                    json.dumps(sorted(participants)),
                    summary,
                    struct.pack(f"<{len(vector)}f", *vector),
                    session,
                ),
            )

    def transcript(self, session: str) -> str:
        return "\n".join(
            f"[{r['speaker']}]: {r['text']}"
            for r in self.db.execute(
                "SELECT speaker,text FROM turns WHERE session_id=? ORDER BY rowid",
                (session,),
            )
        )

    def search(
        self,
        scope: str,
        vector: Sequence[float],
        *,
        current_session: str,
        limit: int = 5,
        sessions: bool = False,
    ) -> list[SearchResult]:
        if sessions:
            query = """SELECT summary AS text,'summary' AS speaker,id,vector FROM sessions
                       WHERE scope=? AND id!=? AND vector IS NOT NULL"""
        else:
            query = """SELECT t.text,t.speaker,s.id,t.vector FROM turns t JOIN sessions s
                       ON s.id=t.session_id WHERE s.scope=? AND s.id!=?"""
        norm = math.sqrt(sum(x * x for x in vector))
        matches = []
        for row in self.db.execute(query, (scope, current_session)):
            blob = row["vector"]
            if len(blob) != len(vector) * 4:
                continue
            other = struct.unpack(f"<{len(vector)}f", blob)
            scale = norm * math.sqrt(sum(x * x for x in other))
            score = sum(x * y for x, y in zip(vector, other)) / scale if scale else 0.0
            matches.append(SearchResult(row["text"], row["speaker"], row["id"], score))
        return sorted(matches, key=lambda r: r.score, reverse=True)[:limit]

    def close(self) -> None:
        self.db.close()


@dataclass(frozen=True)
class MemoryConfig:
    enabled: bool = True
    db_path: str | Path = "./data/memory.db"
    scope: str | None = None


class RoomMemory:
    def __init__(
        self, scope: str, db_path: str | Path = "./data/memory.db", *, embedder=None
    ):
        self.scope = scope
        self.embedder = embedder or Embedder()
        self.store = MemoryStore(db_path)
        self.session_id = self.store.start_session(scope)
        self.participants: set[str] = set()
        self._writes: set[asyncio.Task] = set()
        self._errors: list[Exception] = []

    def add_participant(self, identity: str) -> None:
        self.participants.add(identity)

    async def store_turn(self, speaker: str, text: str, is_agent: bool) -> None:
        if not is_agent:
            self.add_participant(speaker)
        previous = tuple(self._writes)

        async def write():
            vector = await self.embedder.embed(text)
            if previous:
                await asyncio.gather(*previous, return_exceptions=True)
            self.store.add_turn(self.session_id, speaker, text, is_agent, vector)

        task = asyncio.create_task(write())
        self._writes.add(task)

        def joined(done):
            self._writes.discard(done)
            if not done.cancelled() and (exc := done.exception()):
                self._errors.append(exc)

        task.add_done_callback(joined)

    async def search_relevant(
        self, text: str, turn_limit: int = 5, session_limit: int = 2
    ) -> str:
        query = await self.embedder.embed(text)
        results = self.store.search(
            self.scope, query, current_session=self.session_id, limit=turn_limit
        )
        results += self.store.search(
            self.scope,
            query,
            current_session=self.session_id,
            limit=session_limit,
            sessions=True,
        )
        return "\n".join(f"[{r.speaker}] {r.text}" for r in results)

    async def end_session(self, llm: LLMPlugin) -> None:
        await self._flush()
        transcript = self.store.transcript(self.session_id)
        if not transcript:
            return
        prompt = [
            {
                "role": "system",
                "content": "Summarize this conversation, including key facts and decisions.",
            },
            {"role": "user", "content": transcript},
        ]
        async with aclosing(
            llm.chat(prompt, LLMChatOptions(plain_text=True))
        ) as chunks:
            summary = "".join(
                [c.text async for c in chunks if c.type in ("token", "segment")]
            ).strip()
        if summary:
            self.store.finish(
                self.session_id,
                self.participants,
                summary,
                await self.embedder.embed(summary),
            )

    async def _flush(self):
        await asyncio.gather(*self._writes, return_exceptions=True)
        if self._errors:
            raise self._errors.pop(0)

    async def close(self) -> None:
        try:
            await self._flush()
        finally:
            self.store.close()
