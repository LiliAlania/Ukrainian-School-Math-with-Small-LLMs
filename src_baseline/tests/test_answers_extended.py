import unittest
from src.answers import extract_answer, normalize_answer

class ExtractionTests(unittest.TestCase):
    def test_explicit_results(self):
        cases = [('2 + 3 = 5','5'),('x = 2 * 3\nx = 6','6'),('2,1 + 3,2 = 5,3','5.3'),('5. **Відповідь:** 12','12'),('Дробова частина: 2/3','2/3'),('Відповідь: $\\frac{2}{4}$','1/2'),('1 220','1220'),('0.50','0.5')]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_answer(extract_answer(raw)),expected)
    def test_no_solving(self):
        for raw in ['2 + 3','x = 2 * 3','Потрібно знайти 12','Відповідь: 2 або 3','']:
            self.assertIsNone(extract_answer(raw))
    def test_representation(self):
        self.assertNotEqual(normalize_answer('0.5'),normalize_answer('1/2'))

if __name__ == '__main__':
    unittest.main()
