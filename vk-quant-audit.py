"""Specialize the direct quantized matrix shaders offline. No Vulkan device."""
import csv
from pathlib import Path
import re
import subprocess
import sys

root = Path('.lab/vk35275/d5e0eb68afd59d5b1270378611f51b24e396de95')
sub = Path('ggml/src/ggml-vulkan')
src = root/'src'/sub
shaders = src/'vulkan-shaders'
ids = (shaders/'ggml_type_ids.glsl').read_text()
backend = (src/'ggml-vulkan.cpp').read_text()
registered = backend.split('static const ggml_type non_lut_quant_types[] = {')[1].split('};')[0]
types = {}
for fmt in ('Q4_K','Q5_0','Q8_0'):
    key = 'GGML_TYPE_'+fmt
    assert key in registered
    types[fmt] = re.search(r'#define\s+'+key+r'\s+(\d+)u',ids)[1]
assert 'layout (constant_id = 12) const uint MmTypeA' in (shaders/'mul_mm.comp').read_text()
variants = root/'build'/sub/'ggml-vulkan-shader-variants.cpp'
writer = csv.writer(sys.stdout,lineterminator='\n')
writer.writerow('shader format type_id accumulator add16 add32 fma16 fma32 mixed_dot32 rounded_to_half'.split())
seen = set()
for line in variants.open():
    m = re.fullmatch(r'const char (matmul_quant_f32(?:_dot2)?(?:_f16acc)?)_data\[\] = "(.*)";',line.strip())
    if not m:
        continue
    name,spec = m.groups()
    header,*flags = spec.removesuffix(r'\n').split(r'\n')
    assert header==f'{name} mul_mm.comp 0' and 'MULMAT_QUANT=1' in flags
    acc = dict(f.split('=',1) for f in flags)['ACC_TYPE']
    spv = subprocess.check_output(['glslc','--target-env=vulkan1.2','-O',
                                   *['-D'+f for f in flags],str(shaders/'mul_mm.comp'),'-o','-'])
    before = subprocess.check_output(['spirv-dis','-'],input=spv).decode()
    assert ' SpecId 12\n' in before
    for fmt,num in types.items():
        binary = subprocess.check_output(['spirv-opt','--set-spec-const-default-value','12:'+num,
                                          '--freeze-spec-const','--fold-spec-const-op-composite',
                                          '--eliminate-dead-branches','--eliminate-dead-code-aggressive',
                                          '-','-o','-'],input=spv)
        subprocess.run(['spirv-val','--target-env','vulkan1.2','-'],input=binary,check=True)
        text = subprocess.check_output(['spirv-dis','-'],input=binary,text=False).decode()
        counts = []
        for op in ('OpFAdd','OpExtInst'):
            for typ in ('half','float'):
                counts.append(sum(bool(re.search(rf'{op} %(?:v\d+)?{typ}\b',line))
                                  for line in text.splitlines() if op!='OpExtInst' or ' Fma ' in line))
        mixed = [line for line in text.splitlines() if 'VALVE %float ' in line]
        if '_dot2' in name and not mixed:
            raise ValueError([line for line in text.splitlines() if 'VALVE' in line][:4])
        rounded = 0
        for line in mixed:
            dest = line.split()[0]
            rounded += int(bool(re.search(r'OpFConvert %half '+dest+r'\b',text)))
        counts.extend([len(mixed),rounded])
        assert ' SpecId 12\n' not in text and sum(counts)
        assert (name,fmt) not in seen
        seen.add((name,fmt))
        writer.writerow([name,fmt,num,acc,*counts])
assert len(seen)==12
