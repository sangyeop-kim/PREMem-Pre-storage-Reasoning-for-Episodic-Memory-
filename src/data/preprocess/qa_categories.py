import sys
from collections import defaultdict

sys.path.append(".")
from src.utils.io import read_pickle, save_pickle

if __name__ == "__main__":
    qa_types = {}
    qa_list = read_pickle(f"dataset/processed/locomo/qa.pkl")
    qa_type = defaultdict(list)

    for qa in qa_list:
        qa_type[qa["question_type"].replace("open-domain-knowledge", "single-hop")].append(
            qa["question_id"]
        )
    qa_types["locomo"] = qa_type

    qa_list = read_pickle(f"dataset/processed/longmemeval/qa_s.pkl")
    qa_type = defaultdict(list)

    for qa in qa_list:
        if "single" in qa["question_type"]:
            question_type = "single-hop"
        else:
            question_type = qa["question_type"].replace("session", "hop")

        if qa["question_id"].endswith("_abs"):
            question_type = "adversarial"
        qa_type[question_type].append(qa["question_id"])
    qa_types["longmemeval_s"] = qa_type

    save_pickle(qa_types, "dataset/processed/qa_categories.pkl")
