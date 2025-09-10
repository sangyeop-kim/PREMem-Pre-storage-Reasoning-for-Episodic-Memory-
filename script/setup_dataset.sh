#!/bin/bash
python src/data/download.py
python src/data/preprocess/locomo.py
python src/data/preprocess/longmemeval.py
python src/data/preprocess/qa_categories.py