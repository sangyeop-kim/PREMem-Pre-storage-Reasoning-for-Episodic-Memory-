import os
import sys
import argparse
import pandas as pd
from tqdm import tqdm

sys.path.append(".")
from src.model.embedding import EMBEDDING_MODEL_POOL
from src.utils.io import read_jsonl, save_pickle, read_pickle


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Post-process and save episodic memory embeddings."
    )
    parser.add_argument(
        "--dataset_name", type=str, default="locomo", choices=["locomo", "longmemeval_s"]
    )
    parser.add_argument("--model_name", type=str, default="gpt-4.1-nano")
    parser.add_argument(
        "--embedding_model_name",
        default="NovaSearch/stella_en_400M_v5",
        type=str,
        choices=EMBEDDING_MODEL_POOL,
    )
    parser.add_argument("--data_dir", type=str, default="dataset/processed")
    parser.add_argument("--cache_dir", type=str, default=".cache")
    return parser.parse_args()


def fix_incomplete_json(json_str):
    import json

    try:
        return json.loads(json_str)
    except:
        last_brace_pos = json_str.rfind("}")
        if last_brace_pos == -1:
            return {}
        return json.loads(json_str[:last_brace_pos] + "}\n  ]\n}")


def main():
    args = parse_arguments()
    cache_base = f"{args.cache_dir}/{args.dataset_name}/{args.embedding_model_name}/ours/{args.model_name}"

    # Check if already exists
    required_files = [
        f"{cache_base}/embeddings.pkl",
        f"{cache_base}/id2index.pkl",
        f"{cache_base}/id2text.pkl",
        f"{cache_base}/session_pool.pkl",
    ]
    if all([os.path.exists(f) for f in required_files]):
        print("All embedding files already exist.")
        return

    memories = read_jsonl(
        f"{args.cache_dir}/{args.dataset_name}/{args.model_name}/ours.jsonl"
    )

    # Load QA list
    if args.dataset_name.startswith("longmemeval"):
        size_suffix = args.dataset_name.split("_")[-1]
        qa_list = read_pickle(f"{args.data_dir}/longmemeval/qa_{size_suffix}.pkl")
    else:
        qa_list = read_pickle(f"{args.data_dir}/{args.dataset_name}/qa.pkl")

    from src.data.schema import QA

    qa_list = [QA(**qa) for qa in qa_list]

    info_list = []
    for memory in memories:
        info = fix_incomplete_json(memory["response"])
        for key, value in info.items():
            for v in value:
                try:
                    if v["value"] == "none" or v["value"] == "" or v["value"] == []:
                        continue
                    info_list.append(
                        {
                            "session_id": memory["session_id"],
                            "role": memory["role"],
                            "session_date": memory["session_date"],
                            "information_type": key,
                            "key": v["key"],
                            "value": v["value"],
                            "date": v["date"],
                            "message_id": v["message_id"],
                        }
                    )
                except:
                    continue

    info_df = pd.DataFrame(info_list)
    info_df["session_date"] = pd.to_datetime(info_df["session_date"])
    info_df["value"] = info_df["value"].apply(
        lambda x: "\n".join([str(xx) for xx in x]) if isinstance(x, list) else x
    )

    optimized_text = (
        "["
        + info_df["key"]
        + ", "
        + info_df["date"]
        + "]: "
        + info_df["role"]
        + " "
        + info_df["value"].apply(
            lambda x: x[0].lower() + x[1:] if isinstance(x, str) and len(x) > 1 else x
        )
    )

    text_for_embed = (info_df["key"] + ": " + info_df["value"]).tolist()

    # 임베딩 생성
    from src.db import EmbeddingDB
    import asyncio

    async def get_embedder():
        db = await EmbeddingDB.create(
            dataset_name=args.dataset_name,
            embedding_model_name=args.embedding_model_name,
            mode="turn",
            device="cuda",
            base_cache_dir=args.cache_dir,
            data_dir=args.data_dir,
            batch_size=256,
            show_progress_bar=True,
            compress_rate=0.9,
        )
        return db.embedder

    embedder = asyncio.run(get_embedder())
    all_embeddings = embedder.create(text_for_embed)

    embeddings = {}
    id2index = {}
    id2text = {}
    session_pool = {}

    for qa in tqdm(qa_list):
        temp = info_df[info_df["session_id"].apply(lambda x: x in qa.session_pool)]
        role = [role for role in temp["role"].unique()]
        target_role = None
        for r in role:
            if r.lower() in qa.question.lower():
                target_role = r
                break
        if target_role is not None:
            temp = temp[temp["role"] == target_role]
        embeddings[qa.question_id] = all_embeddings[temp.index]
        id2index[qa.question_id] = {idx: num for num, idx in enumerate(temp.index)}
        id2text[qa.question_id] = {
            idx: {
                "text": "["
                + temp.loc[idx]["key"]
                + ", "
                + temp.loc[idx]["session_date"].strftime("%Y-%m-%d %A")
                + "]: "
                + temp.loc[idx]["value"],
                "session_date": temp.loc[idx]["session_date"].strftime(
                    "%Y-%m-%d %A %H:%M:%S"
                ),
            }
            for idx in temp.index
        }
        session_pool[qa.question_id] = temp.reset_index(drop=False).rename(
            columns={"index": "id"}
        )

    save_pickle(embeddings, f"{cache_base}/embeddings.pkl")
    save_pickle(id2index, f"{cache_base}/id2index.pkl")
    save_pickle(id2text, f"{cache_base}/id2text.pkl")
    save_pickle(session_pool, f"{cache_base}/session_pool.pkl")


if __name__ == "__main__":
    main()
