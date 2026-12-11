"""Public acceptance tests available to the Factory worker."""
import unittest

__test__ = False  # This suite targets the disposable task workspace.


class BranchTargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import asm
        cls.asm = asm

    def test_round_trip(self):
        for encoder in (self.asm.jump, self.asm.jump0, self.asm.call):
            for address in (0, 17, 8191):
                word = encoder(address)
                with self.subTest(encoder=encoder.__name__, word=word, expected_address=address):
                    self.assertEqual(self.asm.branch_target(word), address)

    def test_reject_other_instructions(self):
        for word in (self.asm.lit(3), self.asm.EXIT, -1, 65536):
            with self.assertRaises(ValueError):
                self.asm.branch_target(word)


if __name__ == '__main__':
    unittest.main()
