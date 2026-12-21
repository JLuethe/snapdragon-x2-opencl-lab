#pragma once
#include <cstdint>

// One graph epoch, one in-order queue. Only compare offsets on the same backing store.
struct pack_span {
    const void *buffer;
    uint64_t offset, bytes;
    bool valid() const { return buffer && bytes && offset<=UINT64_MAX-bytes; }
    bool disjoint(pack_span b) const {
        return valid() && b.valid() && (buffer!=b.buffer || offset+bytes<=b.offset || b.offset+b.bytes<=offset);
    }
};
struct pack_key {
    const void *node;
    pack_span span;
    int64_t width, columns;
    bool allows(pack_key other, pack_span output, bool unordered) const {
        return !unordered && node && node==other.node && width==2048 && columns>=32 && columns<=512 &&
            width==other.width && columns==other.columns && span.buffer==other.span.buffer &&
            span.offset==other.span.offset && span.bytes==other.span.bytes && span.disjoint(output);
    }
};
