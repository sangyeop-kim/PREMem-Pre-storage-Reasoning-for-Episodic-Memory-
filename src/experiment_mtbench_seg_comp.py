import os
import sys
import asyncio
import argparse
from tqdm import tqdm

sys.path.append(".")
from src.db import EmbeddingDB
from src.model.llm import LLMAgent, MODEL_POOL
from src.data.schema import QA, Result
from src.utils.io import read_pickle, read_jsonl, save_jsonl
from src.model.utils import results_to_context
from src.model.embedding import EMBEDDING_MODEL_POOL
from src.memory import MemoryCompressor, ConversationSegmentor


async def async_batch_process_tasks_and_save(tasks, params, output_path, batch_size=128):
    async def safe_execute_task(task):
        try:
            return await task
        except Exception as e:
            # Return None result in case of error
            return None

    for i in tqdm(range(0, len(tasks), batch_size)):
        batch_tasks = tasks[i : i + batch_size]

        # Execute in parallel using gather
        batch_results = await asyncio.gather(
            *[safe_execute_task(task) for task in batch_tasks]
        )

        # Save results after each batch
        save_results_to_jsonl(batch_results, params[i : i + batch_size], output_path)


def save_results_to_jsonl(batch_results, batch_params, output_path):
    # Check if the JSONL file already exists
    if os.path.exists(output_path):
        existing_data = read_jsonl(output_path)
    else:
        existing_data = []

    # Prepare new data to append
    new_data = []
    for response, param in zip(batch_results, batch_params):
        if response is None:
            continue
        new_data.append(
            Result(
                **param,
                response=response.to_dict(),
            ).to_dict()
        )

    # Combine existing data with new data
    combined_data = existing_data + new_data

    # Save combined data back to the JSONL file
    save_jsonl(combined_data, output_path)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Run LLM experiments with various configurations."
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="gpt-4.1-nano",
        choices=MODEL_POOL,
        help="Name of the LLM model.",
    )
    parser.add_argument("--api_base", type=str, default=None, help="API base URL.")
    parser.add_argument(
        "--embedding_model_name",
        type=str,
        default="NovaSearch/stella_en_400M_v5",
        choices=EMBEDDING_MODEL_POOL,
        help="Name of the embedding model.",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="mt_bench",
        choices=["locomo", "mt_bench", "longmemeval_s", "longmemeval_m"],
        help="Name of the dataset.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="turn",
        choices=["turn", "session", "segment"],
        help="Mode of operation.",
    )
    parser.add_argument(
        "--output_dir", type=str, default="output", help="Directory to save outputs."
    )
    parser.add_argument(
        "--data_dir", type=str, default="dataset/processed", help="Directory of the dataset."
    )
    parser.add_argument(
        "--base_dir", type=str, default=".cache", help="Base directory for cache."
    )
    parser.add_argument(
        "--token_budget", type=int, default=4096, help="Token budget for the model."
    )
    parser.add_argument(
        "--temperature", type=float, default=0.7, help="Temperature for sampling."
    )
    parser.add_argument(
        "--batch_size", type=int, default=256, help="Batch size for processing tasks."
    )
    parser.add_argument(
        "--max_tokens", type=int, default=1024, help="Maximum tokens for model output."
    )
    parser.add_argument(
        "--do_compress", type=bool, default=True, help="Whether to compress the model."
    )
    parser.add_argument(
        "--compress_rate", type=float, default=0.9, help="Compression rate for the model."
    )
    parser.add_argument("--top_p", type=float, default=1.0, help="Top-p sampling parameter.")
    parser.add_argument("--timeout", type=int, default=10, help="Timeout for API requests.")
    return parser.parse_args()


def main():
    args = parse_arguments()

    output_path = os.path.join(
        args.output_dir,
        args.dataset_name,
        args.mode,
        args.model_name,
        args.embedding_model_name,
        f"token_budget={args.token_budget}_temperature={args.temperature}",
        "results.jsonl",
    )

    db = EmbeddingDB(
        dataset_name=args.dataset_name,
        embedding_model_name=args.embedding_model_name,
        data_dir=args.data_dir,
        base_dir=args.base_dir,
        mode=args.mode,
    )

    if args.dataset_name.startswith("longmemeval"):
        size_suffix = args.dataset_name.split("_")[-1]
        qa_list = read_pickle(f"{args.data_dir}/longmemeval/qa_{size_suffix}.pkl")
    else:
        qa_list = read_pickle(f"{args.data_dir}/{args.dataset_name}/qa.pkl")

    qa_list = [QA(**qa) for qa in qa_list]

    agent = LLMAgent(model_name=args.model_name)

    # === Segmentor, Compressor 인스턴스 생성 ===
    segmentor = ConversationSegmentor()
    compressor = MemoryCompressor()

    tasks = []
    params = []
    already_done = []

    if os.path.exists(output_path):
        already_done = [result["question_id"] for result in read_jsonl(output_path)]
    for qa in tqdm(qa_list):
        question_id = qa.question_id
        if question_id in already_done:
            continue

        question = qa.question
        answer = qa.answer
        retrieved_results = db.retrieve(
            question,
            k=args.token_budget // 50 if args.mode == "turn" else args.token_budget // 200,
        )
        context, retrieved_results = results_to_context(
            agent, retrieved_results, args.token_budget
        )
        tasks.append(
            agent.get_completion(
                "prompts/chat.yaml",
                question=question,
                context=context,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                top_p=args.top_p,
                api_base=args.api_base,
                timeout=args.timeout,
            )
        )
        params.append(
            {
                "question_id": question_id,
                "question": question,
                "answer": answer,
                "retrieved_results": retrieved_results,
                # "retrieved_results_key": [
                #     retrieved_result["id"] for retrieved_result in retrieved_results
                # ],
            }
        )

    asyncio.run(
        async_batch_process_tasks_and_save(
            tasks, params, output_path, batch_size=args.batch_size
        )
    )


if __name__ == "__main__":
    main()
