import unittest
from src.training.scraper import extract as ex

GOOGLE = ("Google This is a digital copy of a book that was preserved for generations on Hbrary shelves before it was "
          "carefully scanned by Google as part of a project to make the world's books discoverable online. Usage guidelines "
          "Google is proud to partner with libraries to digitize public domain materials. + Keep it legal "
          "About Google Book Search You can search through the full text of this book on the web at http://books.google.com/ ")
BODY = "It was the best of times, it was the worst of times. " * 40


class Boilerplate(unittest.TestCase):
    def test_boilerplate(self):
        with self.subTest("google preamble and back page removed"):
            out = ex.strip_archive_boilerplate(GOOGLE + BODY + "\nDigitized by Google\n" + GOOGLE)
            self.assertNotIn("digital copy", out); self.assertNotIn("books.google", out); self.assertNotIn("Digitized by", out)
            self.assertIn("best of times", out)
        with self.subTest("unclosed block is left alone"):
            txt = "This is a digital copy of a book that was preserved " + BODY
            self.assertEqual(ex.strip_archive_boilerplate(txt), txt.strip())
        with self.subTest("plain text untouched"):
            self.assertEqual(ex.strip_archive_boilerplate(BODY), BODY.strip())


class Safety(unittest.TestCase):
    def test_safety(self):
        with self.subTest("book with random digit runs passes"):
            text = BODY * 40 + " 4111 1111 1111 1111 " + " ".join(str(i) for i in range(1, 40)) + " 123-45-6789 table 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5"
            self.assertFalse(ex.scan(text).reject)
        with self.subTest("many real looking cards rejected"):
            text = BODY + "".join(f" 4111 1111 1111 1111 note{i}" for i in range(4))
            r = ex.scan(text); self.assertTrue(r.reject); self.assertIn("card", r.reason)
        with self.subTest("many ssns rejected"):
            self.assertTrue(ex.scan(BODY + " 123-45-6789 987-65-4321 111-22-3333").reject)
        with self.subTest("secrets still rejected"):
            self.assertTrue(ex.scan(BODY + " AKIAABCDEFGHIJKLMNOP").reject)


if __name__ == "__main__":
    unittest.main()
