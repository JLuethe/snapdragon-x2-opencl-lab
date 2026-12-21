"""Check a local Cascade GGUF before device initialization. Requires gguf-py."""
from pathlib import Path
import re
import sys


def validate(path, reader):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Expected a regular GGUF at {path}")
    if re.search(r'-\d{5}-of-\d{5}\.gguf$', path.name):
        raise ValueError("Only single-file Cascade models are supported")
    r = reader(str(path))
    if r.fields['general.architecture'].contents() != 'nemotron_h_moe':
        raise ValueError('Expected Nemotron hybrid MoE')
    t = next((x for x in r.tensors if x.name == 'blk.51.ffn_up_exps.weight'), None)
    if t is None or tuple(t.shape) != (2688, 1856, 128):
        raise ValueError('Expected layer 51 up experts [2688,1856,128]')
    size = path.stat().st_size
    if any(x.data_offset + x.n_bytes > size for x in r.tensors):
        raise ValueError('Truncated GGUF')
    return t.tensor_type.name


if __name__ == '__main__':
    from gguf import GGUFReader
    print(validate(Path(sys.argv[1]), GGUFReader))
