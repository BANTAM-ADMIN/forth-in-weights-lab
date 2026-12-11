import subprocess
import sys
import unittest

__test__ = False  # This suite targets the disposable task workspace.


class BranchAddressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import asm
        cls.asm = asm

    def test_invalid_addresses(self):
        for encode in (self.asm.jump, self.asm.jump0, self.asm.call):
            for target in (-1, 8192):
                with self.subTest(encoder=encode.__name__, target=target):
                    with self.assertRaises(ValueError):
                        encode(target)

    def test_valid_encodings(self):
        self.assertEqual(self.asm.jump(8191), 0x1fff)
        self.assertEqual(self.asm.jump0(0), 0x2000)
        self.assertEqual(self.asm.call(23), 0x4017)

    def test_optimized_python(self):
        result = subprocess.run([sys.executable, '-O', '-c',
                                 'import asm\ntry: asm.jump(8192)\nexcept ValueError: raise SystemExit(0)\nraise SystemExit(1)'])
        self.assertEqual(result.returncode, 0)


if __name__ == '__main__':
    unittest.main()
