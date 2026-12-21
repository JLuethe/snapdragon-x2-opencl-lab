"""Share the exact pack body between a split control and a fused RMS/scale/Q8 kernel."""
from pathlib import Path
import os
q=Path('q4-cpu.cl').read_text()
q=q[q.index('inline float quotient'):].split('\n}',1)[0]+'\n}\n'
pack=Path('pack-q8.cl').read_text()
body=pack[pack.index('    size_t column'):]
body=body.replace('    global float *input = (global float *)(src+offset) + idx*32;','')
body=body.replace('vload4(j, input);','(vload4(j,input+idx*32)*scale)*vload4(j,gain+lane*32);')
fused='''
kernel void rms_pack(global float *input, global float *gain, global char4 *out, int cols, int blocks) {
    local float2 partial[128];
    int row=get_group_id(0);
    int lane=get_local_id(0);
    int width=blocks*32;
    float scale=lab_rms_scale(input+row*width,width,1.e-5f,partial);
#ifdef SPLIT
    for(int i=lane;i<width;i+=get_local_size(0))
        ((global float*)out)[row*width+i]=(input[row*width+i]*scale)*gain[i];
}
#else
    if(lane>=blocks) return;
    size_t idx=(size_t)row*blocks+lane;
'''+body+'\n#endif\n'
Path(os.environ.get('X2_PACK_SOURCE','.lab/rms-pack.cl')).write_text('#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n'+q+Path('rms-cpu.cl').read_text()+pack+
    '#define SPLIT\n'+fused.replace('void rms_pack','void rms_only')+'#undef SPLIT\n'+fused)
