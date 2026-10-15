import unittest

from lingua import LanguageDetectorBuilder

from training_material.instruct.filter_english_sft import (
    filter_text, messages_from_standard, RULE_VERSION
)

class ConservativeEnglishSftTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.detector=LanguageDetectorBuilder.from_all_languages().build()
 def test_english_prose(self):
  self.assertIsNone(filter_text("I would love to hear more about the history of the old railway station and its community events.",self.detector))
 def test_code(self):
  for text in ("Please write Python code for sorting a list of names.",
               "Here is an example: def greet(name): return name",
               "Use a shell script to rename these documents.",
               "Run git clone https://example.com/sample for the project.",
               "Discuss a Unity asset for the game engine and how it is created.",
               "Here is the example: print('hello')",
               "Write an algorithm that orders events by date."):
   with self.subTest(text=text):
    self.assertEqual(filter_text(text,self.detector),"code")
 def test_mathematics(self):
  for text in ("Solve the algebra equation for the missing number.",
               "Calculate the average of the results and explain the formula.",
               "What is the value of 24 + 89?",
               "Can you explain 10% annual growth?",
               "Explain the derivative of this function.",
               "What is a graph and how is it used to plot data?",
               "How many people can fit inside this large auditorium?"):
   with self.subTest(text=text):
    self.assertEqual(filter_text(text,self.detector),"math")
 def test_non_english(self):
  for text in ("Je voudrais visiter ce grand musee avec mes enfants. Pouvez vous me conseiller un endroit tranquille?",
               "Hola, como estas? Quiero visitar una biblioteca y encontrar libros interesantes.",
               "Сегодня я хочу узнать больше о городе и посетить местный музей.",
               "Bonjour, comment allez vous?"):
   with self.subTest(text=text):
    self.assertIsNotNone(filter_text(text,self.detector))
 def test_mixed_language(self):
  self.assertEqual(filter_text("Please write about the weather in the old city.\n\nBonjour, comment allez-vous aujourd'hui?",self.detector),"foreign_phrase")
 def test_pii_and_links(self):
  self.assertEqual(filter_text("Please contact me at someone@example.com with the details.",self.detector),"pii")
 def test_messages(self):
  self.assertIsNotNone(messages_from_standard({"messages":[{"role":"user","content":"Tell me a story"},{"role":"assistant","content":"Once upon a time..."}]}))
  self.assertIsNone(messages_from_standard({"messages":[{"role":"assistant","content":"orphan"}]}))
if __name__=="__main__":unittest.main()
