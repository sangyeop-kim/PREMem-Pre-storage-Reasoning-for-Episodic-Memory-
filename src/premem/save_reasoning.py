import os
import sys
import argparse
import asyncio
import logging
import hashlib
import json
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.append(".")
from src.db import EmbeddingDB
from src.model.llm import LLMAgent, MODEL_POOL
from src.data.schema import QA, Result
from src.utils.io import read_pickle, read_jsonl, save_jsonl, save_pickle
from src.evaluation.run import evaluate
from src.model.utils import results_to_context
from src.model.embedding import EMBEDDING_MODEL_POOL


def parse_arguments():
    parser = argparse.ArgumentParser(description="Process episodic memory reasoning results.")
    parser.add_argument("--model_name", type=str, default="gpt-4.1-nano")
    parser.add_argument("--api_base", type=str, default=None)
    parser.add_argument(
        "--embedding_model_name",
        type=str,
        default="NovaSearch/stella_en_400M_v5",
        choices=EMBEDDING_MODEL_POOL,
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="locomo",
        choices=["locomo", "longmemeval_s"],
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="ours/gpt-4.1-nano",
        help="Choices: turn, session, segment, segment_compressed, or custom path",
    )
    parser.add_argument("--output_dir", type=str, default="output")
    parser.add_argument("--data_dir", type=str, default="dataset/processed")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--base_cache_dir", type=str, default=".cache")
    parser.add_argument("--token_budget", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--embedding_batch_size", type=int, default=256)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--show_progress_bar", type=bool, default=True)
    parser.add_argument("--compress_rate", type=float, default=0.9)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--timeout", type=int, default=50)
    return parser.parse_args()


# 로깅 레벨 조정
logging.getLogger("LiteLLM").setLevel(logging.WARNING)


def fix_incomplete_json(json_str):
    """
    Fix an incomplete JSON string by finding the last valid object delimiter,
    removing trailing commas, and adding necessary closing brackets.
    """
    if json_str.startswith("```json\n") and json_str.rstrip().endswith("```"):
        json_str = json_str.strip("```json\n").strip("```")
    try:
        return json.loads(json_str)
    except Exception:
        last_brace_pos = json_str.rfind("}")
        if last_brace_pos == -1:
            return {}
        return json.loads(json_str[:last_brace_pos] + "}\n  ]\n}")


def get_md5_hash(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def main():
    args = parse_arguments()

    # EmbeddingDB 초기화 (비동기)
    loop = asyncio.get_event_loop()
    db = loop.run_until_complete(
        EmbeddingDB.create(
            dataset_name=args.dataset_name,
            embedding_model_name=args.embedding_model_name,
            mode=args.mode,
            device=args.device,
            base_cache_dir=args.base_cache_dir,
            data_dir=args.data_dir,
            batch_size=args.embedding_batch_size,
            show_progress_bar=args.show_progress_bar,
            compress_rate=args.compress_rate,
        )
    )

    # QA 리스트 로드
    if args.dataset_name.startswith("longmemeval"):
        size_suffix = args.dataset_name.split("_")[-1]
        qa_list = read_pickle(f"{args.data_dir}/longmemeval/qa_{size_suffix}.pkl")
    else:
        qa_list = read_pickle(f"{args.data_dir}/{args.dataset_name}/qa.pkl")
    qa_list = [QA(**qa) for qa in qa_list]

    # 캐시 경로
    emb_path = f".cache/{args.dataset_name}/{args.embedding_model_name}/ours_reasoning/{args.model_name}/embeddings.pkl"
    idx_path = f".cache/{args.dataset_name}/{args.embedding_model_name}/ours_reasoning/{args.model_name}/id2index.pkl"
    text_path = f".cache/{args.dataset_name}/{args.embedding_model_name}/ours_reasoning/{args.model_name}/id2text.pkl"
    pool_path = f".cache/{args.dataset_name}/{args.embedding_model_name}/ours_reasoning/{args.model_name}/session_pool.pkl"

    # 이미 생성된 경우 스킵
    if not (
        os.path.exists(emb_path)
        and os.path.exists(idx_path)
        and os.path.exists(text_path)
        and os.path.exists(pool_path)
    ):
        # 세션 풀 로드
        session_pools = read_pickle(
            f".cache/{args.dataset_name}/{args.embedding_model_name}/ours/{args.model_name}/session_pool.pkl"
        )
        unique_session_pools = []
        hash_to_session_pools = {}
        question_to_hash_key_mapping = {}

        for question_id, temp_df in session_pools.items():
            str_df = str(temp_df)
            hash_key = get_md5_hash(str_df)
            question_to_hash_key_mapping[question_id] = hash_key
            hash_to_session_pools[hash_key] = temp_df

        # 메모리 프래그먼트 reasoning 결과 로드
        memories = read_jsonl(
            f".cache/{args.dataset_name}/{args.model_name}/ours_reasoning.jsonl"
        )

        info_list = []
        for memory in memories:
            info = fix_incomplete_json(memory["response"])
            session_pool_df = hash_to_session_pools[memory["hash_key"]]
            session_ids = session_pool_df["session_id"].unique()
            sorted_index = pd.to_datetime(
                session_pool_df.drop_duplicates(subset=["session_id"])["session_date"],
                format="%Y-%m-%d %A %H:%M:%S",
            ).argsort()
            session_ids = session_ids[sorted_index]
            session_date = (
                session_pool_df[
                    session_pool_df["session_id"] == session_ids[memory["idx_key"][0]]
                ]
                .iloc[memory["idx_key"][1]]["session_date"]
                .strftime("%Y-%m-%d %A %H:%M:%S")
            )
            for insights in info.get("extended_insight", []):
                try:
                    info_list.append(
                        {
                            "hash_key": memory["hash_key"],
                            "idx_key": memory["idx_key"],
                            "remain_key": memory["remain_key"],
                            "inference_type": insights["inference_type"],
                            "key": insights["key"],
                            "value": insights["value"],
                            "date": insights["date"],
                            "session_date": session_date,
                        }
                    )
                except Exception:
                    continue

        info_df = pd.DataFrame(info_list)
        optimized_text = (
            "["
            + info_df["key"]
            + ", "
            + info_df["date"]
            + "]: "
            + info_df["value"].apply(
                lambda x: x[0].lower() + x[1:] if isinstance(x, str) and len(x) > 1 else x
            )
        )
        text_for_embed = (info_df["key"] + ": " + info_df["value"]).tolist()
        all_embeddings = db.embedder.create(text_for_embed)

        embeddings = {}
        id2index = {}
        id2text = {}
        session_pool = {}

        for qa in tqdm(qa_list):
            hash_key = question_to_hash_key_mapping[qa.question_id]
            temp = info_df[info_df["hash_key"] == hash_key]
            embeddings[qa.question_id] = all_embeddings[temp.index]
            id2index[qa.question_id] = {idx: num for num, idx in enumerate(temp.index)}
            id2text[qa.question_id] = {
                idx: {
                    "text": optimized_text.loc[idx],
                    "session_date": temp.loc[idx]["session_date"],
                }
                for idx in temp.index
            }
            session_pool[qa.question_id] = temp.reset_index(drop=False).rename(
                columns={"index": "id"}
            )

        # 디렉토리 생성
        out_dir = os.path.dirname(emb_path)
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)
            print(f"Created directory: {out_dir}")

        save_pickle(embeddings, emb_path)
        save_pickle(id2index, idx_path)
        save_pickle(id2text, text_path)
        save_pickle(session_pool, pool_path)


if __name__ == "__main__":
    main()
