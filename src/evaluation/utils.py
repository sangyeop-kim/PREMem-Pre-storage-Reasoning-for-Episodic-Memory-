from collections import defaultdict


def get_question_category_map(qa_categories: defaultdict) -> dict:
    category_map = {}
    for key, value in qa_categories.items():
        category_map[key] = {vv: k for k, v in value.items() for vv in v}
    return category_map
