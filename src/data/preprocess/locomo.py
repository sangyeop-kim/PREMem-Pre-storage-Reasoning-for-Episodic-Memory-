import os
import sys
from tqdm import tqdm
from uuid import uuid4

sys.path.append(".")
from src.utils.io import read_json, save_pickle
from src.data.schema import Message, Session, QA
from src.utils.date import str_to_datetime, datetime_to_str


def process_session(sample, session_idx, sessions_list):
    """
    Process a single session from Locomo data.

    Args:
        sample: Raw sample data containing conversation
        session_idx: Index of the session
        sessions_list: List to which processed sessions will be added

    Returns:
        Session object with processed conversation
    """
    temp_session_id = f"session_{session_idx}"
    session_id = f"{sample['sample_id']}_{temp_session_id}"
    session_date = sample["conversation"][f"{temp_session_id}_date_time"]
    session_date = datetime_to_str(str_to_datetime(session_date))

    # Process messages
    conversation = sample["conversation"][temp_session_id]
    conversation = [
        Message(message_id=msg["dia_id"], role=msg["speaker"], content=msg["text"])
        for msg in conversation
    ]

    # Additional metadata
    others = {
        "event_summary": sample["event_summary"][f"events_session_{session_idx}"],
        "observation": sample["observation"][f"session_{session_idx}_observation"],
        "session_summary": sample["session_summary"][f"session_{session_idx}_summary"],
    }

    # Create session object
    session = Session(
        session_id=session_id,
        session_date=session_date,
        conversation=conversation,
        others=others,
    ).to_dict()

    sessions_list.append(session)
    return session


def process_sample_sessions(sample, sessions_list):
    """
    Process all sessions in a sample and add them to the sessions list.

    Args:
        sample: Sample containing Locomo sessions
        sessions_list: List to which processed sessions will be added

    Returns:
        List of session objects processed from this sample
    """
    session_pool = []

    for session_idx, _ in enumerate(sample["event_summary"], 1):
        session = process_session(sample, session_idx, sessions_list)
        session_pool.append(session["session_id"])

    return session_pool


def create_qa_object(qa_data, sample_id, session_pool, type_map):
    """
    Create a QA object from Locomo data.

    Args:
        qa_data: QA data containing question and answer
        sample_id: ID of the sample
        session_pool: List of session objects relevant to this QA
        type_map: Mapping from category numbers to question types

    Returns:
        QA object
    """
    is_adversarial = qa_data["category"] == 5

    return QA(
        question_id=uuid4().hex,
        question_type=type_map[qa_data["category"]],
        question_date="",
        question=qa_data["question"],
        session_pool=session_pool,
        answer=(
            qa_data["answer"]
            if not is_adversarial
            else "I don't know the answer to this question as it contains information I cannot verify."
        ),
        abs_or_adversarial=is_adversarial,
        evidence={"sessions": [], "messages": qa_data["evidence"]},
        others=(
            {"adversarial_answer": qa_data["adversarial_answer"]} if is_adversarial else {}
        ),
    ).to_dict()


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
        os.path.join(output_dir, "qa_locomo.pkl"),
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
        for file_name in ["sessions.pkl", "qa_locomo.pkl"]:
            file_path = os.path.join(output_dir, file_name)
            if os.path.exists(file_path):
                os.remove(file_path)
                print(f"  Removed: {file_path}")


def process_locomo(locomo_path, output_dir, force_reprocess=False):
    """
    Process Locomo dataset and save the processed data.
    If all processed files already exist, skip processing unless force_reprocess is True.

    Args:
        locomo_path: Path to the Locomo dataset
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
    print("Loading Locomo dataset...")
    locomo = read_json(locomo_path)

    # Initialize containers
    sessions = []
    qa_locomo = []

    # Define type mapping
    type_map = {
        1: "single-hop",
        2: "multi-hop",
        3: "temporal-reasoning",
        4: "open-domain-knowledge",
        5: "adversarial",
    }

    # Process samples
    print("Processing Locomo dataset...")
    for sample in tqdm(locomo):
        # Process sessions
        session_pool = process_sample_sessions(sample, sessions)

        # Create QA objects
        for qa in sample["qa"]:
            qa_locomo.append(
                create_qa_object(qa, sample["sample_id"], session_pool, type_map)
            )

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Save processed data
    print("Saving processed data...")
    save_pickle(sessions, os.path.join(output_dir, "sessions.pkl"))
    save_pickle(qa_locomo, os.path.join(output_dir, "qa.pkl"))

    print("Processing complete!")

    # Return counts for verification
    return {"sessions": len(sessions), "qa": len(qa_locomo)}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Process Locomo dataset")
    parser.add_argument(
        "--force", action="store_true", help="Force reprocessing even if files exist"
    )
    args = parser.parse_args()

    # Paths to data files
    LOCOMO_PATH = "dataset/raw/locomo/locomo10.json"
    LOCOMO_OUTPUT_DIR = "dataset/processed/locomo"

    # Process the data
    counts = process_locomo(
        LOCOMO_PATH,
        LOCOMO_OUTPUT_DIR,
        force_reprocess=args.force,
    )

    # Print summary if processing was done
    if counts:
        print("\nProcessing Summary:")
        print(f"Sessions: {counts['sessions']}")
        print(f"Locomo QA: {counts['qa']}")
    else:
        print("\nProcessing skipped. Files already exist.")
        print("Use --force to reprocess if needed.")
