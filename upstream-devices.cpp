#include "ggml-backend.h"
#include <cstdio>
int main() {
    ggml_backend_load_all();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const auto dev = ggml_backend_dev_get(i);
        std::printf("%s %s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
    }
}
