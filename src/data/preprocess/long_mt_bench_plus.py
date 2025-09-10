# src/data/preprocess/mt_bench.py
import os
import sys
import re
from tqdm import tqdm
from uuid import uuid4
from datetime import datetime
from datasets import load_dataset

sys.path.append(".")
from src.utils.io import save_pickle
from src.data.schema import Message, Session, QA
from src.utils.date import datetime_to_str


def process_session(conversation_id, session_data, session_idx):
    """
    Process a single session from MT-Bench data.

    Args:
        conversation_id: Unique identifier for the conversation
        session_data: Raw session data containing messages
        session_idx: Index of the session

    Returns:
        tuple: (Session object, session_id)
    """
    session_id = f"{conversation_id}_{session_idx}"
    conversation = []

    for turn_idx, turn in enumerate(session_data):
        # Extract conversation patterns from each string

        # Split by [role]: pattern with newlines
        parts = re.split(r"(\[(?:human|bot)\]:)", turn)

        # Remove empty string at start if present
        if parts and not parts[0].strip():
            parts.pop(0)

        # Process role and content pairs
        for i in range(0, len(parts), 2):
            if i + 1 < len(parts):
                role = parts[i].strip("[]:\t ")
                content = parts[i + 1].strip()

                message = Message(
                    message_id=f"{session_id}-{len(conversation)}",
                    role=role,
                    content=content,
                )
                conversation.append(message)

    # Create session object
    session = Session(
        session_id=session_id,
        session_date=datetime_to_str(datetime.now()),
        conversation=conversation,
        others={},
    ).to_dict()

    return session, session_id


def process_sample_sessions(sample, sessions_list):
    """
    Process all sessions in a sample and add them to the sessions list.

    Args:
        sample: Sample containing MT-Bench sessions
        sessions_list: List to which processed sessions will be added

    Returns:
        List of session IDs processed from this sample
    """
    session_pool = []

    for session_idx, session_data in enumerate(sample["sessions"], 1):
        session, session_id = process_session(
            sample["conversation_id"], session_data, session_idx
        )
        sessions_list.append(session)
        session_pool.append(session_id)

    return session_pool


def create_qa_objects(sample, session_pool):
    """
    Create QA objects from MT-Bench data.

    Args:
        sample: Sample data containing questions and answers
        session_pool: List of session IDs relevant to these QAs

    Returns:
        list: List of QA objects
    """
    qa_list = []

    for question, answer in zip(sample["questions"], sample["answers"]):
        qa_obj = QA(
            question_id=uuid4().hex,
            question_type="",
            question_date=datetime_to_str(datetime.now()),
            question=question,
            session_pool=session_pool,
            answer=answer,
            abs_or_adversarial=False,
            evidence={"sessions": [], "messages": []},
            others={},
        ).to_dict()
        qa_list.append(qa_obj)

    return qa_list


def check_processed_files(output_dir):
    """
    Check if all required processed files exist.

    Args:
        output_dir: Directory where processed files should be located

    Returns:
        bool: True if all files exist, False otherwise
    """
    required_files = [
        os.path.join(output_dir, "sessions.pkl"),
        os.path.join(output_dir, "qa.pkl"),
    ]

    for file_path in required_files:
        if not os.path.exists(file_path):
            return False

    return True


def clean_output_directory(output_dir):
    """
    Remove existing files in the output directory to start fresh.

    Args:
        output_dir: Directory to clean
    """
    if os.path.exists(output_dir):
        print(f"Cleaning output directory: {output_dir}")
        # Remove individual files first
        for file_name in ["sessions.pkl", "qa.pkl"]:
            file_path = os.path.join(output_dir, file_name)
            if os.path.exists(file_path):
                os.remove(file_path)
                print(f"  Removed: {file_path}")


def process_mt_bench(output_dir, force_reprocess=False):
    """
    Process MT-Bench dataset and save the processed data.
    If all processed files already exist, skip processing unless force_reprocess is True.

    Args:
        output_dir: Directory to save the processed data
        force_reprocess: If True, reprocess even if files already exist

    Returns:
        dict: Counts of processed items or None if skipped
    """
    # Check if all required files already exist
    if not force_reprocess and check_processed_files(output_dir):
        print(f"All processed files already exist in {output_dir}. Skipping processing.")
        return None

    # Clean output directory to start fresh
    clean_output_directory(output_dir)

    # Load data
    print("Loading MT-Bench dataset...")
    mt_bench = load_dataset("panzs19/Long-MT-Bench-Plus")["test"]

    # Initialize containers
    sessions = []
    qa_items = []

    # Process samples
    print("Processing MT-Bench dataset...")
    for sample in tqdm(mt_bench):
        # Process sessions
        session_pool = process_sample_sessions(sample, sessions)

        # Create QA objects
        qa_items.extend(create_qa_objects(sample, session_pool))

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Save processed data
    print("Saving processed data...")
    save_pickle(sessions, os.path.join(output_dir, "sessions.pkl"))
    save_pickle(qa_items, os.path.join(output_dir, "qa.pkl"))

    print("Processing complete!")

    # Return counts for verification
    return {"sessions": len(sessions), "qa": len(qa_items)}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Process MT-Bench dataset")
    parser.add_argument(
        "--force", action="store_true", help="Force reprocessing even if files exist"
    )
    args = parser.parse_args()

    # Paths to output directory
    MT_BENCH_OUTPUT_DIR = "dataset/processed/mt_bench"

    # Process the data
    counts = process_mt_bench(MT_BENCH_OUTPUT_DIR, force_reprocess=args.force)

    # Print summary if processing was done
    if counts:
        print("\nProcessing Summary:")
        print(f"Sessions: {counts['sessions']}")
        print(f"MT-Bench QA: {counts['qa']}")
    else:
        print("\nProcessing skipped. Files already exist.")
        print("Use --force to reprocess if needed.")
