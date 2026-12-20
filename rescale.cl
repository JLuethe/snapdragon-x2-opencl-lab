// For the scalar expf used on a new tile maximum. Keep the residual of
// each multiply and add before the final round back to a single float.
#pragma OPENCL FP_CONTRACT OFF
inline float2 lab_add(float2 a, float2 b) {
    float h = a.x+b.x, t = h-a.x;
    float l = ((a.x-(h-t))+(b.x-t))+(a.y+b.y);
    float s = h+l;
    return (float2)(s, (h-s)+l);
}
inline float2 lab_mul(float2 a, float2 b) {
    float h = a.x*b.x;
    float l = fma(a.x,b.x,-h) + (a.x*b.y+a.y*b.x);
    float s = h+l;
    return (float2)(s, (h-s)+l);
}
inline float lab_rescale(float x) {
    if (x < -87.f) return exp(x);
    float2 z = lab_mul((float2)(x,0), LAB_INV);
    float k = floor(z.x);
    float2 frac = lab_add(z,(float2)(-k,0));
    if (frac.x > 0.5f || (frac.x == 0.5f && frac.y > 0)) k++;
    float2 r = lab_add(z,(float2)(-k,0));
    float2 p = lab_add(lab_mul(LAB_C3,r),LAB_C2);
    p = lab_add(lab_mul(p,r),LAB_C1);
    p = lab_add(lab_mul(p,r),(float2)(1,0));
    int i = (int)k;
    return ldexp(lab_mul(p,powers[i & 31]).x,i >> 5);
}
