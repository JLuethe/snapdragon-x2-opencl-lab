// Compare the first 512-token microbatch. The callback can prevent graph fusion.
struct observed_op {
    std::string name;
    std::string op;
    std::vector<float> values;
    std::vector<float> activation;
    std::string weight_type;
};
static std::vector<observed_op> recorded;
static bool replay = std::getenv("LAB_REPLAY") != nullptr;
static bool reset_blocks = false;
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
    observed_op item{t->name, ggml_op_desc(t), std::vector<float>(ggml_nelements(t)), {}, ""};
    if (replay && t->op == GGML_OP_MUL_MAT) {
        const auto *x = t->src[1];
        check(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
        item.activation.resize(ggml_nelements(x));
        ggml_backend_tensor_get(x, item.activation.data(), 0, ggml_nbytes(x));
        item.weight_type = ggml_type_name(t->src[0]->type);
    }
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
    if (replay && t->op == GGML_OP_MUL_MAT) {
        check(item.weight_type == ref.weight_type && item.activation.size() == ref.activation.size());
        check(std::memcmp(item.activation.data(), ref.activation.data(), item.activation.size()*sizeof(float)) == 0);
    }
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
    printf("%zu,%s,%s,%s,%zu,%zu,%.10g,%.10g", size_t(found - recorded.begin()), t->name, item.op.c_str(),
           ggml_backend_buffer_name(t->buffer), ref.values.size(), changed, norm ? error / norm : 0, peak);
    if (reset_blocks && (item.name == "l_out-3" || item.name == "l_out-7" || item.name == "l_out-11")) {
        // At each four-layer boundary restore the CPU residual before the next block.
        ggml_backend_tensor_set(t, ref.values.data(), 0, ggml_nbytes(t));
    }
    if (replay) {
        // Measure first, then restore the reference before any consumer executes.
        printf(",%s,%zu", item.weight_type.c_str(), item.activation.size());
        ggml_backend_tensor_set(t, ref.values.data(), 0, ggml_nbytes(t));
        std::vector<float>().swap(ref.activation);
    }
    puts("");
    ++compared;
    fflush(stdout);
    std::vector<float>().swap(ref.values);
    return true;
}
