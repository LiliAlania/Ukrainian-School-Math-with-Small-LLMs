import unittest
from src.answers import extract_answer, normalize_answer, numerically_equal

class AnswerTests(unittest.TestCase):
    def test_formats(self):
        for raw, expected in [('1 220','1220'),('17,70','17.7'),('3.50','3.5'),('6/8','3/4'),('005','5'),('−2','-2'),('1/0',None),('2+3',None)]:
            self.assertEqual(normalize_answer(raw),expected)
    def test_extraction(self):
        self.assertEqual(extract_answer('Пояснення\n**Відповідь: 17,70 кг**'),'17,70')
        self.assertEqual(extract_answer(r'Відповідь: $\frac{1}{2}$'),'1/2')
        self.assertIsNone(extract_answer('Проміжний результат 12'))
        self.assertEqual(extract_answer('42 см'),'42')
    def test_representation(self):
        self.assertTrue(numerically_equal('0.5','1/2'))
        self.assertNotEqual(normalize_answer('0.5'),normalize_answer('1/2'))

if __name__ == '__main__':
    unittest.main()
