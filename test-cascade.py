"""No model weights or devices required."""
from pathlib import Path
from types import SimpleNamespace as Obj
import runpy
import tempfile
import unittest

validate = runpy.run_path(str(Path(__file__).with_name('cascade-model.py')))['validate']


class Selection(unittest.TestCase):
    def test_selection(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'test v2a.gguf'
            tensor = Obj(name='blk.51.ffn_up_exps.weight', shape=(2688,1856,128),
                         tensor_type=Obj(name='IQ4_NL'), data_offset=0, n_bytes=4)
            reader = Obj(tensors=[tensor], fields={
                'general.architecture': Obj(contents=lambda: 'nemotron_h_moe')})
            def check(p):
                return validate(p, lambda _: reader)
            with self.assertRaises(ValueError):
                check(path)
            path.write_bytes(b'GGUF')
            self.assertEqual(check(path), 'IQ4_NL')
            link = path.with_name('alias.gguf')
            link.symlink_to(path)
            shard = path.with_name('part-00001-of-00002.gguf')
            shard.write_bytes(b'GGUF')
            for p in (link, shard):
                with self.assertRaises(ValueError):
                    check(p)
            for key, value in [('shape', (1,)), ('name', 'other'), ('n_bytes', 10)]:
                old = getattr(tensor, key)
                setattr(tensor, key, value)
                with self.assertRaises(ValueError):
                    check(path)
                setattr(tensor, key, old)


if __name__ == '__main__':
    unittest.main()
