# Source from the lab root. An alternate model always gets a distinct result name.
cascade_model() {
    model=${CASCADE_MODEL:-"$HOME/local-ai/nemotron-cascade-3-snapdragon/models/cascade-3-Q4_K_M.gguf"}
    local root=${CASCADE_RUNTIME:-"$HOME/local-ai/nemotron-cascade-3-snapdragon"}
    local type
    type=$(PYTHONPATH="$root/llama.cpp/gguf-py" "$root/.venv/bin/python" cascade-model.py "$model") || return 2
    label=cascade
    if [[ -n ${CASCADE_MODEL:-} ]]; then
        label="cascade-$(basename "$model" .gguf)-$type"
    fi
    printf 'model=%q label=%q layer51_up=%s\n' "$model" "$label" "$type" >&2
}
