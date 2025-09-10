SINGLE_SAMPLE_SCORE_PROMPT = """You are an AI evaluator tasked with assessing the accuracy of predicted answers to questions. Your goal is to determine how well the predicted answer aligns with the expected (gold) answer and provide a numerical score.

You will be given the following information:

<question>
{question}
</question>

<gold_answer>
{gold_answer}
</gold_answer>

<predicted_answer>
{predicted_answer}
</predicted_answer>

Instructions:
1. Carefully read the question, gold answer, and predicted answer.
2. Analyze the relationship between the gold answer and the predicted answer.
3. Consider the following criteria:
   - Does the predicted answer address the same topic as the gold answer?
   - For time-related questions, does the predicted answer refer to the same time period, even if the format differs?
   - Is the core information in the predicted answer consistent with the gold answer, even if expressed differently?
4. Assign a score from 0 to 100, where:
   - 0 means the predicted answer is completely unrelated or incorrect
   - 100 means the predicted answer perfectly matches the gold answer
   - Scores in between reflect partial correctness or relevance
5. Output your result as a single integer only. Do not use JSON or any other format.

Important:
- Do not include any examples in your analysis or output.
- Provide only the integer score as your output, with no explanation or formatting.

Score:"""