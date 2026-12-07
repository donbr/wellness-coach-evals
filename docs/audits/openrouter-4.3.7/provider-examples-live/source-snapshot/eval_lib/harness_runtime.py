"""Explicit provider dependencies, shared wire budget, and owned client lifecycle.

Only OpenAI-compatible transports are implemented here today. The profile
schema reserves native Gemini/Anthropic adapter IDs; those must be implemented
and instrumented before these templates can dispatch any requests.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit

import httpx

from eval_lib.harness_config import ModelProfile, RuntimeSettings


class HarnessStopped(BaseException):
    """Non-retryable stop that SDKs/metric Exception handlers cannot swallow."""


class RequestBudget:
    def __init__(self, path: Path, profile: ModelProfile, settings: RuntimeSettings):
        self.path, self.profile, self.settings = path, profile, settings
        self.count = 0
        self.example_counts = {}
        self.stopped = False
        self.next_dispatch = 0.0
        self.lock = threading.RLock()
        self.scope = ContextVar("harness_request_scope", default={})

    def write(self, event: str, **fields):
        with self.lock, self.path.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"event": event, **self.scope.get(), **fields}, default=str) + "\n")

    @contextmanager
    def context(self, **fields):
        token = self.scope.set({**self.scope.get(), **fields})
        try:
            yield
        finally:
            self.scope.reset(token)

    def reserve(self, role: str, request: httpx.Request):
        spec = self.profile.require(role)
        base = urlsplit(spec.base_url)
        body = json.loads(request.content)
        endpoint = base.path.rstrip("/") + ("/embeddings" if role == "embedding" else "/chat/completions")
        if (request.method != "POST" or request.url.scheme != "https"
                or request.url.host != base.hostname or request.url.port != base.port
                or request.url.path != endpoint or request.url.query
                or body.get("model") != spec.model
                or any(k in body for k in ("models", "plugins"))
                or body.get("stream") is True
                or (role != "coach" and "tools" in body)):
            raise HarnessStopped("Request rejected by role/model/endpoint allowlist")
        with self.lock:
            if self.stopped or self.count >= self.settings.max_requests:
                raise HarnessStopped("Shared request budget exhausted or prior terminal failure")
            example = self.scope.get().get("example")
            example_cap = self.settings.max_requests_per_example
            if example and example_cap and self.example_counts.get(example, 0) >= example_cap:
                raise HarnessStopped("Per-example request budget exhausted")
            # All roles, threads, and scenarios in this process share this pacer.
            delay = self.next_dispatch - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.next_dispatch = time.monotonic() + self.settings.min_interval_seconds
            self.count += 1
            if example:
                self.example_counts[example] = self.example_counts.get(example, 0) + 1
            attempt = self.count
            self.write("dispatch", role=role, attempt=attempt, model=spec.model,
                       endpoint=endpoint, schema=body.get("response_format", {}).get("type"),
                       logprobs_requested=body.get("logprobs", False),
                       tools_present=bool(body.get("tools")),
                       body_sha256=hashlib.sha256(request.content).hexdigest())
            return attempt, time.monotonic()

    def finish(self, role, attempt, started, response=None, error=None):
        data = {}
        if response is not None:
            try:
                parsed = response.json()
                if isinstance(parsed, dict):
                    data = parsed
            except ValueError:
                pass
        status = response.status_code if response is not None else None
        detail = data.get("error")
        metadata = detail.get("metadata", {}) if isinstance(detail, dict) else {}
        terminal = bool(error or status in (401, 402, 403, 429) or (status and status >= 500) or (status == 200 and detail))
        with self.lock:
            self.stopped = self.stopped or terminal
            self.write("response", role=role, attempt=attempt, status=status,
                       seconds=time.monotonic() - started, error=error,
                       limit_source=metadata.get("limit_source"), provider_code=metadata.get("provider_code"),
                       response_id=data.get("id"), resolved_model=data.get("model"),
                       provider=data.get("provider"), usage=data.get("usage"),
                       finish_reasons=[c.get("finish_reason") for c in data.get("choices", [])],
                       logprobs_present=any(bool(c.get("logprobs")) for c in data.get("choices", [])),
                       vector_dimensions=[len(d["embedding"]) for d in data.get("data", [])
                                          if isinstance(d, dict) and isinstance(d.get("embedding"), list)])
        return terminal

    def wrap_sync(self, role, inner):
        budget = self

        class Counted(httpx.BaseTransport):
            def handle_request(self, request):
                attempt, started = budget.reserve(role, request)
                try:
                    response = inner.handle_request(request)
                    response.read()
                except Exception as exc:
                    budget.finish(role, attempt, started, error=type(exc).__name__)
                    raise HarnessStopped("Transport failure; no automatic retry") from exc
                if budget.finish(role, attempt, started, response=response):
                    raise HarnessStopped("Terminal HTTP response; inspect ledger")
                return response

            def close(self):
                inner.close()

        return Counted()

    def wrap_async(self, role, inner):
        budget = self

        class Counted(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request):
                attempt, started = await asyncio.to_thread(budget.reserve, role, request)
                try:
                    response = await inner.handle_async_request(request)
                    await response.aread()
                except Exception as exc:
                    budget.finish(role, attempt, started, error=type(exc).__name__)
                    raise HarnessStopped("Transport failure; no automatic retry") from exc
                if budget.finish(role, attempt, started, response=response):
                    raise HarnessStopped("Terminal HTTP response; inspect ledger")
                return response

            async def aclose(self):
                await inner.aclose()

        return Counted()


class ProviderRuntime:
    def __init__(self, profile, settings, budget, *, storage_root: Path,
                 sync_transport_factory=None, async_transport_factory=None):
        self.profile, self.settings, self.budget = profile, settings, budget
        self.storage_root = storage_root
        self.sync_transport_factory = sync_transport_factory or (lambda: httpx.HTTPTransport(retries=0))
        self.async_transport_factory = async_transport_factory or (lambda: httpx.AsyncHTTPTransport(retries=0))
        self._sync_http = {}
        self._sync_sdk = {}
        self._chat_clients = []
        self._chat_async_http = []
        self._qdrant_clients = []

    def key(self, role):
        spec = self.profile.require(role)
        key = os.environ.get(spec.api_key_env)
        if not key:
            raise ValueError(f"Set {spec.api_key_env} in the environment or repository .env")
        return key

    def sync_http(self, role):
        if role not in self._sync_http:
            self._sync_http[role] = httpx.Client(
                transport=self.budget.wrap_sync(role, self.sync_transport_factory()),
                timeout=self.settings.timeout_seconds, follow_redirects=False)
        return self._sync_http[role]

    def sync_sdk(self, role):
        from openai import OpenAI
        if role not in self._sync_sdk:
            spec = self.profile.require(role)
            self._sync_sdk[role] = OpenAI(api_key=self.key(role), base_url=spec.base_url,
                max_retries=0, http_client=self.sync_http(role))
        return self._sync_sdk[role]

    @asynccontextmanager
    async def async_sdk(self, role):
        from openai import AsyncOpenAI
        spec = self.profile.require(role)
        async with httpx.AsyncClient(
            transport=self.budget.wrap_async(role, self.async_transport_factory()),
            timeout=self.settings.timeout_seconds, follow_redirects=False) as http:
            async with AsyncOpenAI(api_key=self.key(role), base_url=spec.base_url,
                                   max_retries=0, http_client=http) as client:
                yield client

    def judge(self, *_args, **_kwargs):
        # Using the installed gateway implementation preserves DeepEval's native
        # schema/logprob algorithms. Client injection is explicit and counted.
        from deepeval.models import OpenRouterModel
        runtime = self
        spec = self.profile.require("judge")
        active = ContextVar("active_judge_sdk")

        class ConfiguredJudge(OpenRouterModel):
            PROVIDER_LABEL = spec.provider

            def load_model(self, async_mode=False):
                return active.get() if async_mode else runtime.sync_sdk("judge")

            async def _a_generate(self, *args, **kwargs):
                async with runtime.async_sdk("judge") as client:
                    token = active.set(client)
                    try:
                        return await super()._a_generate(*args, **kwargs)
                    finally:
                        active.reset(token)

            async def _a_generate_raw_response(self, *args, **kwargs):
                async with runtime.async_sdk("judge") as client:
                    token = active.set(client)
                    try:
                        return await super()._a_generate_raw_response(*args, **kwargs)
                    finally:
                        active.reset(token)

            async def aclose(self):
                # Runtime owns shared sync clients; async clients close per call.
                pass

        return ConfiguredJudge(model=spec.model, api_key=self.key("judge"), base_url=spec.base_url,
            temperature=self.settings.temperature, generation_kwargs={
                "max_tokens": self.settings.max_output_tokens, **spec.generation})

    def chat(self, **_legacy_options):
        from langchain_openai import ChatOpenAI
        spec = self.profile.require("coach")
        async_http = httpx.AsyncClient(
            transport=self.budget.wrap_async("coach", self.async_transport_factory()),
            timeout=self.settings.timeout_seconds, follow_redirects=False)
        self._chat_async_http.append(async_http)
        client = ChatOpenAI(model=spec.model, api_key=self.key("coach"), base_url=spec.base_url,
            temperature=self.settings.temperature, max_tokens=self.settings.max_output_tokens,
            model_kwargs=spec.generation, use_responses_api=False, timeout=self.settings.timeout_seconds,
            max_retries=0, http_client=self.sync_http("coach"), http_async_client=async_http)
        self._chat_clients.append(client)
        return client

    def build_coach(self, retriever):
        from coach.agent import build_coach_trace
        return build_coach_trace(retriever, model_name=self.profile.require("coach").model, llm=self.chat())

    def embeddings(self):
        from langchain_openai import OpenAIEmbeddings
        spec = self.profile.require("embedding")
        return OpenAIEmbeddings(model=spec.model, api_key=self.key("embedding"), base_url=spec.base_url,
            max_retries=0, request_timeout=self.settings.timeout_seconds,
            check_embedding_ctx_length=False, chunk_size=64,
            model_kwargs={"encoding_format": "float", **spec.generation},
            http_client=self.sync_http("embedding"))

    def build_knowledge_base(self):
        from langchain_community.document_loaders import TextLoader
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from langchain_qdrant import QdrantVectorStore
        from qdrant_client import QdrantClient
        from qdrant_client.http.models import Distance, VectorParams
        from eval_lib.harness_config import ROOT

        spec = self.profile.require("embedding")
        identity = hashlib.sha256(json.dumps(spec.model_dump(), sort_keys=True).encode()).hexdigest()[:16]
        directory = self.storage_root / identity
        collection = f"wellness_{identity}"
        documents = []
        for name in ("HealthWellnessGuide.txt", "MentalHealthGuide.txt"):
            documents += TextLoader(str(ROOT / "data" / name)).load()
        chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100).split_documents(documents)
        embedding = self.embeddings()
        dimension = len(embedding.embed_query("test"))
        directory.mkdir(parents=True, exist_ok=True)
        client = QdrantClient(path=str(directory))
        self._qdrant_clients.append(client)
        try:
            if not client.collection_exists(collection):
                client.create_collection(collection, vectors_config=VectorParams(size=dimension, distance=Distance.COSINE))
            store = QdrantVectorStore(client=client, collection_name=collection, embedding=embedding)
            if client.count(collection).count == 0:
                store.add_documents(chunks)
            self.budget.write("kb_ready", model=spec.model, dimension=dimension,
                              collection=collection, storage=str(directory), chunks=len(chunks))
            return store.as_retriever(search_kwargs={"k": 3}), [c.page_content for c in chunks], client
        except BaseException:
            client.close()
            raise

    def close(self):
        # Also close KBs if an example aborted before its finally block.
        for client in self._qdrant_clients:
            client.close()
        for client in self._sync_sdk.values():
            client.close()
        for client in self._chat_clients:
            client.root_client.close()
        for client in self._sync_http.values():
            client.close()
        if self._chat_async_http:
            async def close_async():
                for client in self._chat_clients:
                    await client.root_async_client.close()
                for client in self._chat_async_http:
                    await client.aclose()
            asyncio.run(close_async())
