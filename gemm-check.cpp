// Exact small integers test both full and partial vector widths at nonzero C.
#include "ops.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "binary-ops.h"
#include "simd-gemm.h"
#include <cstdio>
#include <vector>

int main() {
    constexpr int K = 7;
    for (int m : {1, 3, 4, 5, 8}) {
        for (int n : {1, 3, 4, 5, 15, 16, 17, 64, 128}) {
            std::vector<float> a(m*K), b(K*n), c(m*n, 3.0f);
            for (int i=0; i<m*K; ++i) a[i] = i+1;
            for (int i=0; i<K*n; ++i) b[i] = (i%5)+1;
            simd_gemm(c.data(), a.data(), b.data(), m, K, n);
            int errors = 0;
            for (int i=0; i<m; ++i) {
                for (int j=0; j<n; ++j) {
                    float expected = 3.0f;
                    for (int k=0; k<K; ++k) expected += a[i*K+k]*b[k*n+j];
                    errors += expected != c[i*n+j];
                }
            }
            printf("%d,%d,%d,%d\n",m,K,n,errors);
        }
    }
}
