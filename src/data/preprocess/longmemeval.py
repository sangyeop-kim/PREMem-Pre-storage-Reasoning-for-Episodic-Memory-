import os
import sys
from tqdm import tqdm
from uuid import uuid4

sys.path.append(".")
from src.utils.io import read_json, save_pickle
from src.data.schema import Message, Session, QA
from src.utils.date import str_to_datetime, datetime_to_str


def remove_duplicate_sessions(sessions):
    """
    Remove duplicate sessions by session_id, keeping the latest session.

    Args:
        sessions: List of Session objects

    Returns:
        List of Session objects with duplicates removed
    """
    unique_sessions = {}

    # The last occurrence of each session will be kept (typically the most recent one)
    for session in sessions:
        unique_sessions[session["session_id"]] = session

    # Convert dictionary values to a list
    return list(unique_sessions.values())


def process_session(session_data, session_id, session_date):
    """
    Process a single session from raw data.

    Args:
        session_data: Raw session data containing messages
        session_id: ID for the session
        session_date: Date of the session

    Returns:
        Session object with processed conversation
    """
    # Convert date format
    session_date = datetime_to_str(str_to_datetime(session_date))

    # Process messages
    conversation = []
    for msg_idx, msg in enumerate(session_data):
        msg_id = f"{session_id}-{msg_idx}"
        message = Message(message_id=msg_id, role=msg["role"], content=msg["content"])
        conversation.append(message)

    # Create session object
    session = Session(
        session_id=session_id,
        session_date=session_date,
        conversation=conversation,
        others={},
    ).to_dict()

    return session


def process_sample_sessions(sample, sessions_list):
    """
    Process all sessions in a sample and add them to the sessions list.

    Args:
        sample: Sample containing haystack sessions
        sessions_list: List to which processed sessions will be added

    Returns:
        List of session IDs processed from this sample
    """
    session_pool = []

    for session_data, session_id, session_date in zip(
        sample["haystack_sessions"], sample["haystack_session_ids"], sample["haystack_dates"]
    ):
        session = process_session(session_data, session_id, session_date)

        # Skip empty sessions
        if len(session["conversation"]) == 0:
            continue

        sessions_list.append(session)
        session_pool.append(session_id)

    return session_pool


def create_qa_object(sample, session_pool):
    """
    Create a QA object from a sample.

    Args:
        sample: Sample data containing question and answer
        session_pool: List of session IDs relevant to this QA

    Returns:
        QA object
    """
    return QA(
        question_id=sample["question_id"],
        question_type=sample["question_type"],
        question_date=sample["question_date"],
        question=sample["question"],
        session_pool=session_pool,
        answer=sample["answer"],
        abs_or_adversarial=sample["question_id"].endswith("_abs"),
        evidence={"session": sample["answer_session_ids"], "messages": []},
        others={},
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
        os.path.join(output_dir, "qa_s.pkl"),
        os.path.join(output_dir, "qa_m.pkl"),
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
        for file_name in ["sessions.pkl", "qa_s.pkl", "qa_m.pkl"]:
            file_path = os.path.join(output_dir, file_name)
            if os.path.exists(file_path):
                os.remove(file_path)
                print(f"  Removed: {file_path}")


def process_longmemeval(
    longmemeval_s_path, longmemeval_m_path, output_dir, force_reprocess=False
):
    """
    Process LongMemEval dataset and save the processed data.
    If all processed files already exist, skip processing unless force_reprocess is True.

    Args:
        longmemeval_s_path: Path to the LongMemEval small dataset
        longmemeval_m_path: Path to the LongMemEval medium dataset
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
    print("Loading LongMemEval datasets...")
    longmemeval_s = read_json(longmemeval_s_path)
    longmemeval_m = read_json(longmemeval_m_path)

    # Convert medium dataset to dictionary for faster lookup
    longmemeval_m = {sample["question_id"]: sample for sample in longmemeval_m}

    # Initialize containers
    sessions = []
    qa_s = []  # QA objects for small dataset
    qa_m = []  # QA objects for medium dataset

    # Process samples from the small dataset
    print("Processing LongMemEval dataset...")
    for sample in tqdm(longmemeval_s):
        # Process sessions from small dataset
        session_pool_s = process_sample_sessions(sample, sessions)

        # Create QA object for small dataset
        qa_s.append(create_qa_object(sample, session_pool_s))

        # Process corresponding sample from medium dataset
        m_sample = longmemeval_m[sample["question_id"]]

        # Process sessions from medium dataset
        session_pool_m = process_sample_sessions(m_sample, sessions)

        # Create QA object for medium dataset
        qa_m.append(create_qa_object(m_sample, session_pool_m))

    # Remove duplicate sessions
    print("Removing duplicate sessions...")
    unique_sessions = remove_duplicate_sessions(sessions)
    print(f"Original sessions: {len(sessions)}, Unique sessions: {len(unique_sessions)}")

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Save processed data
    print("Saving processed data...")
    save_pickle(unique_sessions, os.path.join(output_dir, "sessions.pkl"))
    save_pickle(qa_s, os.path.join(output_dir, "qa_s.pkl"))
    save_pickle(qa_m, os.path.join(output_dir, "qa_m.pkl"))

    print("Processing complete!")

    # Return counts for verification
    return {"sessions": len(unique_sessions), "qa_s": len(qa_s), "qa_m": len(qa_m)}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Process LongMemEval dataset")
    parser.add_argument(
        "--force", action="store_true", help="Force reprocessing even if files exist"
    )
    args = parser.parse_args()

    # Paths to data files
    LONGMEMEVAL_S_PATH = "dataset/raw/longmemeval/longmemeval_s.json"
    LONGMEMEVAL_M_PATH = "dataset/raw/longmemeval/longmemeval_m.json"
    LONGMEMEVAL_OUTPUT_DIR = "dataset/processed/longmemeval"

    # Process the data
    counts = process_longmemeval(
        LONGMEMEVAL_S_PATH,
        LONGMEMEVAL_M_PATH,
        LONGMEMEVAL_OUTPUT_DIR,
        force_reprocess=args.force,
    )

    # Print summary if processing was done
    if counts:
        print("\nProcessing Summary:")
        print(f"Unique Sessions: {counts['sessions']}")
        print(f"Small Dataset QA: {counts['qa_s']}")
        print(f"Medium Dataset QA: {counts['qa_m']}")
    else:
        print("\nProcessing skipped. Files already exist.")
        print("Use --force to reprocess if needed.")
