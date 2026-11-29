import unittest
import pandas as pd
from src.evaluation import evaluate


class EvaluationTests(unittest.TestCase):
    def test_missing_answer_classification(self):
        """Missing normalized answers (None or NaN, depending on pandas version) must not be 'other_incorrect'."""
        val = pd.DataFrame({'id': ['1', '2', '3', '4', '5'], 'skill': ['a'] * 5, 'statement': ['s'] * 5,
                            'answer': ['5', '5', '5', '0.5', '5'], 'typical_errors': [''] * 5})
        preds = pd.DataFrame({'id': ['1', '2', '3', '4', '5'],
                              'raw_model_output': ['Відповідь: 5', 'без відповіді', 'Відповідь: 7', 'Відповідь: 1/2', ''],
                              'generated_tokens': [5, 64, 5, 5, 1],
                              'hit_token_limit': [False, True, False, False, False], 'seconds': [1.0] * 5})
        result = evaluate(preds, val).set_index('id')
        self.assertEqual(result.error_type.to_dict(),
                         {'1': 'correct', '2': 'truncated_output', '3': 'other_incorrect',
                          '4': 'representation_error', '5': 'empty_output'})


if __name__ == '__main__':
    unittest.main()
