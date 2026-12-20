"""Render the two structured-prompt comparisons separately from llama-bench."""
import json
import math
from statistics import median

CASES = {
    'llama': ('Llama 3.2 1B Q4_0','654db23f1e627a054579768c744c8747e08d1963e1b768f150d2138b13ed84af'),
    'q25': ('Qwen2.5 1.5B Q4_K_M','e8fd8be5fd8f3e591795b2dd414b95dfaf7ac977777fb5d24f4fc6b05fce3aa8'),
}
LABELS = {'cpu':'CPU F16 KV','cpu-q8':'CPU Q8 KV','htp':'HTP0, CPU attention',
          'hex':'HexEngine sketch','hex-full':'HexEngine full INT8'}

def stats(data, model):
    samples=data['samples']
    if data['model']!=model or data['prompt_sha256']!=CASES[model][1] or samples.keys()!=LABELS.keys():
        raise ValueError('wrong fixture or configurations')
    ref=samples['cpu'][0]['response_sha256']
    for backend,rows in samples.items():
        if [r['round'] for r in rows]!=list('abc'):
            raise ValueError('incorrect rounds')
        for r in rows:
            if not all(0<r[key]<math.inf for key in ('ready_ms','first_ms','decode_ms','tg','peak_c')):
                raise ValueError('invalid measurement')
            if not math.isclose(r['tg']*r['decode_ms'],64000) or r['peak_c']>=80 or not 0<r['start_c']<58:
                raise ValueError('inconsistent measurement')
            if (r['response_sha256']!=ref or r['prefix_cpu']!=65 or r['prefix_repeat']!=65):
                raise ValueError('continuation divergence, keep out of matched table')
        values=[r['tg'] for r in rows]
        yield (LABELS[backend],median(r['ready_ms'] for r in rows),
               median(r['first_ms'] for r in rows),median(values),min(values),max(values))

def render(folder):
    lines=['## Paired streaming after a 512-token prompt','',
           'The first 65 generated tokens matched across all three rounds for each structured prompt. '
           'These are scoped continuation checks. Separate fixed-history tests found numerical differences.',
           '', 'Each process warmed up once. Ready and first-token latencies are medians in ms. '
           'Streaming covers the next 64 tokens. CPU and HTP used 12 host threads with a utilization clamp. '
           'HexEngine used native scheduling. CPU variability makes peak-speed comparisons unreliable.',
           '', '[Inputs, measurements and scheduling](https://github.com/JLuethe/snapdragon-x2-hexengine-lab/blob/ebd0437/results/paired.md) · '
           '[Accuracy investigation](https://github.com/JLuethe/snapdragon-x2-hexengine-lab/blob/6132c4d/results/precision.md)','']
    for model,(name,_) in CASES.items():
        lines.extend(['### '+name,'','| Configuration | Ready | First token | Median tokens/s | Range |',
                      '|---|---:|---:|---:|---:|'])
        data=json.loads((folder/f'paired-{model}.json').read_text())
        for label,ready,first,rate,low,high in sorted(stats(data,model),key=lambda row:-row[3]):
            lines.append(f'| {label} | {ready:.1f} | {first:.1f} | {rate:.1f} | {low:.1f}–{high:.1f} |')
        lines.append('')
    return '\n'.join(lines)
