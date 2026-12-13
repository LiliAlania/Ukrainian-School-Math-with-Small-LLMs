"""Extract explicitly stated answers; never solve the input problem."""
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

NUMBER = r'[+\-−]?(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+|\s*/\s*[+\-−]?\d+)?'
UNITS = r'(?:км|см|мм|м|кг|г|мг|л|мл|грн|коп|год|хв|с|шт|дм|т|%)(?:[²³23])?'
ANSWER_LINE = re.compile(r'^\s*('+NUMBER+r')\s*(?:'+UNITS+r')?\s*[.!]?\s*$', re.I)


def _parse_candidate(candidate):
    candidate = candidate.strip().replace('\\(', '').replace('\\)', '').replace('\\[', '').replace('\\]', '').replace('$', '').strip()
    boxed = re.fullmatch(r'\\boxed\{([^{}]+)\}', candidate)
    if boxed:
        candidate = boxed.group(1)
    candidate = re.sub(r'\\(?:d?frac|tfrac)\{([+-]?\d+)\}\{(\d+)\}', r'\1/\2', candidate)
    match = ANSWER_LINE.fullmatch(candidate)
    if match:
        return match.group(1)
    # Read an explicitly stated right-hand side; never evaluate an expression.
    if '=' in candidate:
        rhs = candidate.rsplit('=', 1)[1].strip()
        match = ANSWER_LINE.fullmatch(rhs)
        if match:
            return match.group(1)
    return None


def extract_answer(text):
    if not isinstance(text, str):
        return None
    text = text.replace('**', '').replace('`', '').strip()
    marked = re.findall(r'(?:^|\n)[ \t]*(?:[-*•][ \t]+|\d+[.)][ \t]+)?(?:Відповідь|Answer)[ \t]*:[ \t]*([^\n]*)', text, flags=re.I)
    if marked:
        return _parse_candidate(marked[-1])
    direct = _parse_candidate(text) if '\n' not in text else None
    if direct is not None:
        return direct
    # Conservative fallback: only the final nonempty line, with an explicit
    # equality or a recognized result label. Never pick arbitrary last numbers.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    last = lines[-1]
    labeled = re.fullmatch(r'(?:Результат|Result|Дробова частина)\s*:\s*(.+)', last, re.I)
    if labeled:
        return _parse_candidate(labeled.group(1))
    if '=' in last and re.fullmatch(r'[\w\s.,+−*/×÷:()^²³%\\{}$\-]+(?:=[\w\s.,+−*/×÷:()^²³%\\{}$\-]+)+[.!]?', last):
        return _parse_candidate(last)
    return None


def normalize_answer(value):
    if value is None or not re.fullmatch(NUMBER, str(value).strip()):
        return None
    value = re.sub(r'\s+', '', str(value)).replace('−', '-').replace(',', '.')
    try:
        if '/' in value:
            a, b = map(int, value.split('/'))
            f = Fraction(a, b)
            return str(f.numerator) if f.denominator == 1 else f'{f.numerator}/{f.denominator}'
        d = Decimal(value)
        if not d.is_finite():
            return None
        if not d:
            return '0'
        s = format(d, 'f')
        return s.rstrip('0').rstrip('.') if '.' in s else s
    except (ValueError, ZeroDivisionError, InvalidOperation):
        return None


def numerically_equal(a, b):
    try:
        return a is not None and b is not None and Fraction(a) == Fraction(b)
    except (ValueError, ZeroDivisionError, TypeError):
        return False


def answer_type(value):
    return 'fraction' if '/' in value else 'decimal' if '.' in value else 'integer'
