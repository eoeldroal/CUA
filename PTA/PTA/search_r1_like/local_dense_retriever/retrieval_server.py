# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 Search-R1 Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted from https://github.com/PeterGriffinJin/Search-R1/blob/main/search_r1/search/retrieval_server.py

import argparse
import asyncio
import json
import warnings
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import datasets
import faiss
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RETRIEVER_DIR = REPO_ROOT / "data" / "search_r1_retriever"


def load_corpus(corpus_path: str):
    return datasets.load_dataset("json", data_files=corpus_path, split="train", num_proc=4)


def load_docs(corpus, doc_idxs):
    return [corpus[int(idx)] for idx in doc_idxs]


def load_model(model_path: str, use_fp16: bool = False):
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
    model.eval()
    model.cuda()
    if use_fp16:
        model = model.half()
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    return model, tokenizer


def pooling(pooler_output, last_hidden_state, attention_mask=None, pooling_method="mean"):
    if pooling_method == "mean":
        last_hidden = last_hidden_state.masked_fill(~attention_mask[..., None].bool(), 0.0)
        return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
    if pooling_method == "cls":
        return last_hidden_state[:, 0]
    if pooling_method == "pooler":
        return pooler_output
    raise NotImplementedError("Pooling method not implemented!")


class Encoder:
    def __init__(self, model_name, model_path, pooling_method, max_length, use_fp16):
        self.model_name = model_name
        self.pooling_method = pooling_method
        self.max_length = max_length
        self.model, self.tokenizer = load_model(model_path=model_path, use_fp16=use_fp16)
        self.model.eval()

    @torch.no_grad()
    def encode(self, query_list: list[str], is_query=True) -> np.ndarray:
        if isinstance(query_list, str):
            query_list = [query_list]

        if "e5" in self.model_name.lower():
            prefix = "query: " if is_query else "passage: "
            query_list = [f"{prefix}{query}" for query in query_list]
        if "bge" in self.model_name.lower() and is_query:
            query_list = [f"Represent this sentence for searching relevant passages: {query}" for query in query_list]

        inputs = self.tokenizer(
            query_list,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.cuda() for k, v in inputs.items()}

        if "T5" in type(self.model).__name__:
            decoder_input_ids = torch.zeros((inputs["input_ids"].shape[0], 1), dtype=torch.long).to(
                inputs["input_ids"].device
            )
            output = self.model(**inputs, decoder_input_ids=decoder_input_ids, return_dict=True)
            query_emb = output.last_hidden_state[:, 0, :]
        else:
            output = self.model(**inputs, return_dict=True)
            query_emb = pooling(
                output.pooler_output,
                output.last_hidden_state,
                inputs["attention_mask"],
                self.pooling_method,
            )
            if "dpr" not in self.model_name.lower():
                query_emb = torch.nn.functional.normalize(query_emb, dim=-1)

        query_emb = query_emb.detach().cpu().numpy().astype(np.float32, order="C")
        del inputs, output
        torch.cuda.empty_cache()
        return query_emb


class BaseRetriever:
    def __init__(self, config):
        self.config = config
        self.retrieval_method = config.retrieval_method
        self.topk = config.retrieval_topk
        self.index_path = config.index_path
        self.corpus_path = config.corpus_path

    def _search(self, query: str, num: int, return_score: bool):
        raise NotImplementedError

    def _batch_search(self, query_list: list[str], num: int, return_score: bool):
        raise NotImplementedError

    def search(self, query: str, num: int = None, return_score: bool = False):
        return self._search(query, num, return_score)

    def batch_search(self, query_list: list[str], num: int = None, return_score: bool = False):
        return self._batch_search(query_list, num, return_score)


class BM25Retriever(BaseRetriever):
    def __init__(self, config):
        super().__init__(config)
        from pyserini.search.lucene import LuceneSearcher

        self.searcher = LuceneSearcher(self.index_path)
        self.contain_doc = self.searcher.doc(0).raw() is not None
        if not self.contain_doc:
            self.corpus = load_corpus(self.corpus_path)

    def _search(self, query: str, num: int = None, return_score: bool = False):
        if num is None:
            num = self.topk
        hits = self.searcher.search(query, num)
        if len(hits) < 1:
            return ([], []) if return_score else []
        scores = [hit.score for hit in hits]
        hits = hits[:num]

        if self.contain_doc:
            all_contents = [json.loads(self.searcher.doc(hit.docid).raw())["contents"] for hit in hits]
            results = [
                {
                    "title": content.split("\n")[0].strip('"'),
                    "text": "\n".join(content.split("\n")[1:]),
                    "contents": content,
                }
                for content in all_contents
            ]
        else:
            results = load_docs(self.corpus, [hit.docid for hit in hits])

        return (results, scores) if return_score else results

    def _batch_search(self, query_list: list[str], num: int = None, return_score: bool = False):
        results, scores = [], []
        for query in query_list:
            item_result, item_score = self._search(query, num, True)
            results.append(item_result)
            scores.append(item_score)
        return (results, scores) if return_score else results


class DenseRetriever(BaseRetriever):
    def __init__(self, config):
        super().__init__(config)
        self.index = faiss.read_index(self.index_path)
        if config.faiss_gpu:
            clone_options = faiss.GpuMultipleClonerOptions()
            clone_options.useFloat16 = True
            clone_options.shard = True
            self.index = faiss.index_cpu_to_all_gpus(self.index, co=clone_options)

        self.corpus = load_corpus(self.corpus_path)
        self.encoder = Encoder(
            model_name=self.retrieval_method,
            model_path=config.retrieval_model_path,
            pooling_method=config.retrieval_pooling_method,
            max_length=config.retrieval_query_max_length,
            use_fp16=config.retrieval_use_fp16,
        )
        self.batch_size = config.retrieval_batch_size

    def _search(self, query: str, num: int = None, return_score: bool = False):
        if num is None:
            num = self.topk
        query_emb = self.encoder.encode(query)
        scores, idxs = self.index.search(query_emb, k=num)
        results = load_docs(self.corpus, idxs[0])
        return (results, scores[0].tolist()) if return_score else results

    def _batch_search(self, query_list: list[str], num: int = None, return_score: bool = False):
        if isinstance(query_list, str):
            query_list = [query_list]
        if num is None:
            num = self.topk

        results = []
        scores = []
        for start_idx in tqdm(range(0, len(query_list), self.batch_size), desc="Retrieval process: "):
            query_batch = query_list[start_idx : start_idx + self.batch_size]
            batch_emb = self.encoder.encode(query_batch)
            batch_scores, batch_idxs = self.index.search(batch_emb, k=num)
            batch_scores = batch_scores.tolist()
            batch_idxs = batch_idxs.tolist()

            flat_idxs = sum(batch_idxs, [])
            batch_results = load_docs(self.corpus, flat_idxs)
            batch_results = [batch_results[i * num : (i + 1) * num] for i in range(len(batch_idxs))]

            results.extend(batch_results)
            scores.extend(batch_scores)

            del batch_emb, batch_scores, batch_idxs, query_batch, flat_idxs, batch_results
            torch.cuda.empty_cache()

        return (results, scores) if return_score else results


def get_retriever(config):
    if config.retrieval_method == "bm25":
        return BM25Retriever(config)
    return DenseRetriever(config)


class Config:
    def __init__(
        self,
        retrieval_method: str = "bm25",
        retrieval_topk: int = 10,
        index_path: str = "./index/bm25",
        corpus_path: str = "./data/corpus.jsonl",
        dataset_path: str = "./data",
        data_split: str = "train",
        faiss_gpu: bool = True,
        retrieval_model_path: str = "./model",
        retrieval_pooling_method: str = "mean",
        retrieval_query_max_length: int = 256,
        retrieval_use_fp16: bool = False,
        retrieval_batch_size: int = 128,
    ):
        self.retrieval_method = retrieval_method
        self.retrieval_topk = retrieval_topk
        self.index_path = index_path
        self.corpus_path = corpus_path
        self.dataset_path = dataset_path
        self.data_split = data_split
        self.faiss_gpu = faiss_gpu
        self.retrieval_model_path = retrieval_model_path
        self.retrieval_pooling_method = retrieval_pooling_method
        self.retrieval_query_max_length = retrieval_query_max_length
        self.retrieval_use_fp16 = retrieval_use_fp16
        self.retrieval_batch_size = retrieval_batch_size


class QueryRequest(BaseModel):
    queries: list[str]
    topk: Optional[int] = None
    return_scores: bool = False


app = FastAPI()


@dataclass
class PendingRetrieveRequest:
    queries: list[str]
    topk: int
    return_scores: bool
    future: asyncio.Future


class RetrievalMicroBatcher:
    def __init__(
        self,
        retriever: BaseRetriever,
        *,
        max_queries_per_batch: int,
        batch_window_ms: int,
        max_concurrent_batches: int,
    ):
        self.retriever = retriever
        self.max_queries_per_batch = max_queries_per_batch
        self.batch_window_s = max(0.0, batch_window_ms / 1000.0)
        self.max_concurrent_batches = max(1, max_concurrent_batches)
        self.queue: asyncio.Queue[PendingRetrieveRequest] = asyncio.Queue()
        self._carryover: deque[PendingRetrieveRequest] = deque()
        self._workers: list[asyncio.Task] = []

    async def start(self):
        if self._workers:
            return
        self._workers = [
            asyncio.create_task(self._worker_loop(worker_idx), name=f"retrieval-microbatch-{worker_idx}")
            for worker_idx in range(self.max_concurrent_batches)
        ]

    async def stop(self):
        for worker in self._workers:
            worker.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers = []

    async def submit(self, request: QueryRequest) -> dict:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        await self.queue.put(
            PendingRetrieveRequest(
                queries=request.queries,
                topk=request.topk or config.retrieval_topk,
                return_scores=request.return_scores,
                future=future,
            )
        )
        return await future

    async def _worker_loop(self, worker_idx: int):
        while True:
            pending_batch = await self._collect_batch()
            if not pending_batch:
                continue
            flat_queries = [query for req in pending_batch for query in req.queries]
            topk = pending_batch[0].topk
            return_scores = pending_batch[0].return_scores
            request_count = len(pending_batch)
            query_count = len(flat_queries)
            try:
                if return_scores:
                    results, scores = await asyncio.to_thread(
                        self.retriever.batch_search,
                        flat_queries,
                        topk,
                        True,
                    )
                else:
                    results = await asyncio.to_thread(
                        self.retriever.batch_search,
                        flat_queries,
                        topk,
                        False,
                    )
                    scores = None
                response_payloads = self._build_response_payloads(pending_batch, results, scores)
                for req, payload in zip(pending_batch, response_payloads, strict=True):
                    if not req.future.done():
                        req.future.set_result(payload)
            except Exception as exc:  # noqa: BLE001
                for req in pending_batch:
                    if not req.future.done():
                        req.future.set_exception(exc)
            finally:
                print(
                    f"Processed retrieval micro-batch worker={worker_idx} requests={request_count} queries={query_count}"
                )

    async def _collect_batch(self) -> list[PendingRetrieveRequest]:
        first = await self._next_request()
        pending_batch = [first]
        target_topk = first.topk
        target_return_scores = first.return_scores
        total_queries = len(first.queries)
        deadline = asyncio.get_running_loop().time() + self.batch_window_s

        self._drain_carryover(
            pending_batch,
            target_topk=target_topk,
            target_return_scores=target_return_scores,
            total_queries_ref=[total_queries],
        )
        total_queries = sum(len(req.queries) for req in pending_batch)

        while total_queries < self.max_queries_per_batch:
            timeout = deadline - asyncio.get_running_loop().time()
            if timeout <= 0:
                break
            try:
                req = await asyncio.wait_for(self.queue.get(), timeout=timeout)
            except asyncio.TimeoutError:
                break
            if self._matches_batch(req, target_topk, target_return_scores) and (
                total_queries + len(req.queries) <= self.max_queries_per_batch
            ):
                pending_batch.append(req)
                total_queries += len(req.queries)
            else:
                self._carryover.append(req)
        return pending_batch

    async def _next_request(self) -> PendingRetrieveRequest:
        if self._carryover:
            return self._carryover.popleft()
        return await self.queue.get()

    def _drain_carryover(
        self,
        pending_batch: list[PendingRetrieveRequest],
        *,
        target_topk: int,
        target_return_scores: bool,
        total_queries_ref: list[int],
    ):
        if not self._carryover:
            return
        retained = deque()
        while self._carryover:
            req = self._carryover.popleft()
            total_queries = total_queries_ref[0]
            if self._matches_batch(req, target_topk, target_return_scores) and (
                total_queries + len(req.queries) <= self.max_queries_per_batch
            ):
                pending_batch.append(req)
                total_queries_ref[0] = total_queries + len(req.queries)
            else:
                retained.append(req)
        self._carryover = retained

    @staticmethod
    def _matches_batch(req: PendingRetrieveRequest, topk: int, return_scores: bool) -> bool:
        return req.topk == topk and req.return_scores == return_scores

    @staticmethod
    def _build_response_payloads(
        pending_batch: list[PendingRetrieveRequest],
        flat_results: list,
        flat_scores: Optional[list],
    ) -> list[dict]:
        payloads = []
        cursor = 0
        for req in pending_batch:
            query_count = len(req.queries)
            req_results = flat_results[cursor : cursor + query_count]
            req_scores = flat_scores[cursor : cursor + query_count] if flat_scores is not None else None
            response = []
            for index, single_result in enumerate(req_results):
                if req.return_scores:
                    combined = []
                    for doc, score in zip(single_result, req_scores[index], strict=True):
                        combined.append({"document": doc, "score": score})
                    response.append(combined)
                else:
                    response.append(single_result)
            payloads.append({"result": response})
            cursor += query_count
        return payloads


request_batcher: RetrievalMicroBatcher | None = None


@app.on_event("startup")
async def startup_event():
    await request_batcher.start()


@app.on_event("shutdown")
async def shutdown_event():
    await request_batcher.stop()


@app.post("/retrieve")
async def retrieve_endpoint(request: QueryRequest):
    if not request.topk:
        request.topk = config.retrieval_topk
    return await request_batcher.submit(request)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch the local FAISS retriever.")
    parser.add_argument(
        "--index_path",
        type=str,
        default=str(DEFAULT_RETRIEVER_DIR / "e5_Flat.index"),
        help="Corpus indexing file.",
    )
    parser.add_argument(
        "--corpus_path",
        type=str,
        default=str(DEFAULT_RETRIEVER_DIR / "wiki-18.jsonl"),
        help="Local corpus file.",
    )
    parser.add_argument("--topk", type=int, default=3, help="Number of retrieved passages for one query.")
    parser.add_argument("--retriever_name", type=str, default="e5", help="Name of the retriever model.")
    parser.add_argument(
        "--retriever_model",
        type=str,
        default="intfloat/e5-base-v2",
        help="Path or HF ID of the retriever model.",
    )
    parser.add_argument("--faiss_gpu", action="store_true", help="Use GPU FAISS for search.")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server host.")
    parser.add_argument("--port", type=int, default=8000, help="Server port.")
    parser.add_argument(
        "--batch-window-ms",
        type=int,
        default=10,
        help="Micro-batching window for grouping concurrent /retrieve requests.",
    )
    parser.add_argument(
        "--max-queries-per-batch",
        type=int,
        default=512,
        help="Maximum number of flattened queries to process in a single retrieval batch.",
    )
    parser.add_argument(
        "--max-concurrent-batches",
        type=int,
        default=1,
        help="Maximum number of retrieval micro-batches to execute concurrently.",
    )
    args = parser.parse_args()

    config = Config(
        retrieval_method=args.retriever_name,
        index_path=args.index_path,
        corpus_path=args.corpus_path,
        retrieval_topk=args.topk,
        faiss_gpu=args.faiss_gpu,
        retrieval_model_path=args.retriever_model,
        retrieval_pooling_method="mean",
        retrieval_query_max_length=256,
        retrieval_use_fp16=True,
        retrieval_batch_size=512,
    )

    retriever = get_retriever(config)
    request_batcher = RetrievalMicroBatcher(
        retriever,
        max_queries_per_batch=args.max_queries_per_batch,
        batch_window_ms=args.batch_window_ms,
        max_concurrent_batches=args.max_concurrent_batches,
    )
    uvicorn.run(app, host=args.host, port=args.port)
