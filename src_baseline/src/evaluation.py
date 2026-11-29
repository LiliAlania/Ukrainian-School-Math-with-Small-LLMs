import ast
import json
import pandas as pd
from .answers import extract_answer, normalize_answer, numerically_equal, answer_type


def parse_annotation(value):
    if not value:
        return []
    if isinstance(value, (list, dict)):
        return value
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(value)
        except (ValueError, SyntaxError, TypeError):
            pass
    return None


def evaluate(predictions, validation):
    if predictions.id.duplicated().any() or set(predictions.id) != set(validation.id):
        raise ValueError('Predictions must cover each validation ID exactly once')
    result = validation.merge(predictions, on='id', validate='one_to_one').rename(columns={'answer': 'ground_truth'})
    result['extracted_answer'] = result.raw_model_output.map(extract_answer)
    result['normalized_answer'] = result.extracted_answer.map(normalize_answer)
    result['canonical_truth'] = result.ground_truth.map(normalize_answer)
    if result.canonical_truth.isna().any():
        raise ValueError('Invalid reference answer')
    result['is_correct'] = result.normalized_answer == result.canonical_truth
    result['is_numerically_correct'] = [numerically_equal(a,b) for a,b in zip(result.normalized_answer,result.canonical_truth)]
    result['answer_type'] = result.canonical_truth.map(answer_type)
    def classify(row):
        if row.is_correct:
            return 'correct'
        if not str(row.raw_model_output).strip():
            return 'empty_output'
        if pd.isna(row.normalized_answer):  # None (pandas<3) or NaN (pandas>=3)
            return 'truncated_output' if row.get('hit_token_limit', False) else 'extraction_error'
        if row.is_numerically_correct:
            return 'representation_error'
        errors = parse_annotation(row.get('typical_errors', ''))
        if isinstance(errors, list):
            for error in errors:
                if isinstance(error, dict) and normalize_answer(error.get('value')) == row.normalized_answer:
                    return 'known_misconception'
        return 'other_incorrect'
    result['error_type'] = result.apply(classify, axis=1)
    if 'steps' in result:
        result['step_count'] = result.steps.map(lambda s: len(v) if isinstance((v := parse_annotation(s)), (list, dict)) else None)
    return result


def grouped_accuracy(result, column):
    return result.groupby(column, dropna=False).is_correct.agg(total='size', correct='sum', accuracy='mean').reset_index()


def summary_metrics(result):
    return {'n': len(result), 'accuracy': float(result.is_correct.mean()),
            'numerical_accuracy': float(result.is_numerically_correct.mean()),
            'extraction_success_rate': float(result.normalized_answer.notna().mean()),
            'invalid_output_rate': float(result.normalized_answer.isna().mean()),
            'mean_generated_tokens': float(result.generated_tokens.mean()) if 'generated_tokens' in result else None}