"""Export an opt-in hook from a verified local build. No build-tree edits."""
import difflib
from pathlib import Path
import subprocess
import sys

src, run, current = map(Path, sys.argv[1:])
unit = 'ggml/src/ggml-cpu/repack.cpp'
pin = '59b716523f1ba73be12a9f0f51eb4c072b7fa523'
if (run/'sustained/exit').read_text().strip() != '0':
    raise ValueError('unverified run')
original = subprocess.check_output(['git','-C',src,'show',pin+':'+unit], text=True)
native = (run/'module/repack.cpp').read_text()
decl, sep, _ = native.partition(original[:200])
if not sep or decl.count('extern "C"') != 2:
    raise ValueError('declarations changed')
anchor = '        ggml_barrier(params->threadpool);'
pos = original.index(anchor, original.index('    void forward_mul_mat(')) + len(anchor)
if not native.startswith(decl + original[:pos]) or not native.endswith(original[pos:]):
    raise ValueError('unexpected native changes')
body = native[len(decl)+pos:-len(original[pos:])]
if body.count('getenv("X2_SME_PANEL") && ') != 1:
    raise ValueError('missing dispatch')
body = body.replace('getenv("X2_SME_PANEL") && ', '')
body = ''.join(line for line in body.splitlines(True) if 'X2_SME_TRACE' not in line)
s = current.read_text()
if original[original.index('    void forward_mul_mat('):original.index('    void forward_mul_mat_id(')] not in s:
    raise ValueError('re-review upstream matrix path')
pos = s.index(anchor, s.index('    void forward_mul_mat(')) + len(anchor)
guard = '#if defined(GGML_CPU_EXPERIMENTAL_SME_IQ4_NL) && defined(__aarch64__) && defined(__linux__)\n'
draft = guard + decl + '#endif\n' + s[:pos] + '\n' + guard + body + '#endif' + s[pos:]
sys.stdout.writelines(difflib.unified_diff(s.splitlines(True), draft.splitlines(True), 'a/'+unit, 'b/'+unit))
