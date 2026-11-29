"""Extract explicitly stated answers; never solve the input problem."""
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

NUMBER = r'[+\-−]?(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+|\s*/\s*[+\-−]?\d+)?'
UNITS = r'(?:км|см|мм|м|кг|г|мг|л|мл|грн|коп|год|хв|с|шт|дм|т|%)(?:[²³23])?'
ANSWER_LINE = re.compile(r'^\s*('+NUMBER+r')\s*(?:'+UNITS+r')?\s*[.!]?\s*$', re.I)


def extract_answer(text):
    if not isinstance(text, str):
        return None
    text = text.replace('**', '').replace('`', '').strip()
    marked = re.findall(r'(?:^|\n)\s*(?:Відповідь|Answer)\s*:\s*([^\n]*)', text, flags=re.I)
    candidate = marked[-1] if marked else text
    candidate = candidate.strip().replace('\\(', '').replace('\\)', '').strip('$ ')
    boxed = re.fullmatch(r'\\boxed\{([^{}]+)\}', candidate)
    if boxed:
        candidate = boxed.group(1)
    latex = re.fullmatch(r'\\(?:d?frac|tfrac)\{([+-]?\d+)\}\{(\d+)\}', candidate)
    if latex:
        candidate = '/'.join(latex.groups())
    match = ANSWER_LINE.fullmatch(candidate)
    return match.group(1) if match else None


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
