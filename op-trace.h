// Compare the first 512-token microbatch. The callback can prevent graph fusion.
struct observed_op {
    std::string name;
    std::string op;
    std::vector<float> values;
};
static std::vector<observed_op> recorded;
static size_t compared = 0;
static bool unmatched = false;
static bool observe(struct ggml_tensor *t, bool ask, void *opaque) {
    if (ask) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t))
            return false;
        switch (t->op) {
        case GGML_OP_GET_ROWS:
        case GGML_OP_RMS_NORM:
        case GGML_OP_MUL:
        case GGML_OP_MUL_MAT:
        case GGML_OP_ROPE:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_GLU:
        case GGML_OP_ADD:
            return ggml_nelements(t) <= 512 * 8192;
        default:
            return false;
        }
    }
    const bool device = opaque != nullptr;
    observed_op item{t->name, ggml_op_desc(t), std::vector<float>(ggml_nelements(t))};
    ggml_backend_tensor_get(t, item.values.data(), 0, ggml_nbytes(t));
    if (!device) {
        recorded.push_back(std::move(item));
        return true;
    }
    // HTP schedules Q/K/V projections before RoPE. Pair by node identity instead of callback order.
    auto found = std::find_if(recorded.begin(), recorded.end(), [&](const observed_op &ref) {
        return ref.name == item.name && ref.op == item.op && ref.values.size() == item.values.size();
    });
    if (found == recorded.end()) {
        unmatched = true;
        fprintf(stderr, "unmatched device node %s %s\n", t->name, item.op.c_str());
        return true;
    }
    auto &ref = *found;
    double norm = 0, error = 0, peak = 0;
    size_t changed = 0;
    for (size_t j = 0; j < ref.values.size(); ++j) {
        const double a = ref.values[j], diff = a - item.values[j];
        norm += a * a;
        error += diff * diff;
        peak = std::max(peak, std::abs(diff));
        changed += diff != 0;
    }
    if (!std::isfinite(error) || (norm == 0 && error != 0)) {
        fprintf(stderr, "invalid norm %s %g %g\n", t->name, norm, error);
        return false;
    }
    printf("%zu,%s,%s,%s,%zu,%zu,%.10g,%.10g\n", size_t(found - recorded.begin()), t->name, item.op.c_str(),
           ggml_backend_buffer_name(t->buffer), ref.values.size(), changed, norm ? error / norm : 0, peak);
    ++compared;
    fflush(stdout);
    std::vector<float>().swap(ref.values);
    return true;
}
