#include <metal_stdlib>
using namespace metal;

constant int tree_edge = -1;
constant int isolated_cycle = -2;
constant int apparent_cycle = -3;

// Edge order: increasing (weight, i, j). Triangle order: increasing
// (highest edge rank, third vertex). Each is a valid refining order of the
// flag filtration. The first triangle with a given highest edge fixes that
// edge's relation; it is removed as a zero-lifetime interval.
kernel void classify_edges(
    device const int2* edges [[buffer(0)]],
    device const int* rank [[buffer(1)]],
    device int2* relation [[buffer(2)]],
    device int* in_triangle [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    uint e [[thread_position_in_grid]])
{
    const int2 endpoints = edges[e];
    bool has_triangle = false;
    int2 alias(-1);
    for (uint k = 0; k < n; ++k) {
        const int a = rank[endpoints.x * n + k];
        const int b = rank[endpoints.y * n + k];
        if (a < 0 || b < 0) {
            continue;
        }
        has_triangle = true;
        if (a < int(e) && b < int(e)) {
            alias = int2(a, b);
            break;
        }
    }
    relation[e] = alias;
    in_triangle[e] = has_triangle;
}

inline int find_root(device int* parent, int x)
{
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

// Kruskal with path halving and union by rank. Non-tree edge coordinates
// are an injective coordinate system on the cycle space of every prefix.
// Pre-eliminate apparent pairs expressed in this basis. One-dimensional
// aliases and exact cancellations require no bitset storage.
kernel void project_cycle_basis(
    device const int2* edges [[buffer(0)]],
    device const int2* relation [[buffer(1)]],
    device const int* in_triangle [[buffer(2)]],
    device int* parent [[buffer(3)]],
    device int* tree_rank [[buffer(4)]],
    device int* kind [[buffer(5)]],
    device int* expansion_row [[buffer(6)]],
    device int* level [[buffer(7)]],
    device int* build_level [[buffer(8)]],
    device int* summary [[buffer(9)]],
    constant uint& first [[buffer(10)]],
    constant uint& end [[buffer(11)]])
{
    int residual = summary[0];
    int rows = summary[1];
    int first_birth = summary[2];
    for (uint e = first; e < end; ++e) {
        const int2 endpoints = edges[e];
        int x = find_root(parent, endpoints.x);
        int y = find_root(parent, endpoints.y);
        const int2 side = relation[e];
        int edge_kind;
        int row = -1;
        int depth = 0;
        int scheduled = -1;

        if (x != y) {
            if (tree_rank[x] < tree_rank[y]) {
                const int swap = x;
                x = y;
                y = swap;
            }
            parent[y] = x;
            if (tree_rank[x] == tree_rank[y]) {
                ++tree_rank[x];
            }
            edge_kind = tree_edge;
        } else if (side.x >= 0) {
            edge_kind = apparent_cycle;
            const int a = expansion_row[side.x];
            const int b = expansion_row[side.y];
            if (a != b) {
                if (a < 0 || b < 0) {
                    const int alias_edge = a < 0 ? side.y : side.x;
                    row = expansion_row[alias_edge];
                    depth = level[alias_edge];
                } else {
                    row = rows++;
                    depth = 1 + max(level[side.x], level[side.y]);
                    scheduled = depth;
                }
            }
        } else if (!in_triangle[e]) {
            edge_kind = isolated_cycle;
        } else {
            if (residual == 0) {
                first_birth = int(e);
            }
            edge_kind = residual++;
            row = rows++;
            scheduled = 0;
        }
        kind[e] = edge_kind;
        expansion_row[e] = row;
        level[e] = depth;
        build_level[e] = scheduled;
    }
    summary[0] = residual;
    summary[1] = rows;
    summary[2] = first_birth;
}

kernel void expand_projected_edges(
    device const int* scheduled [[buffer(0)]],
    device const int* kind [[buffer(1)]],
    device const int2* relation [[buffer(2)]],
    device const int* expansion_row [[buffer(3)]],
    device uint* expansion [[buffer(4)]],
    constant uint& first [[buffer(5)]],
    constant uint& words [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    const int e = scheduled[first + tid / words];
    const uint word = tid % words;
    uint value;
    if (kind[e] >= 0) {
        const uint basis = uint(kind[e]);
        value = word == basis / 32 ? 1u << (basis % 32) : 0;
    } else {
        const int2 side = relation[e];
        value = expansion[uint(expansion_row[side.x]) * words + word]
              ^ expansion[uint(expansion_row[side.y]) * words + word];
    }
    expansion[uint(expansion_row[e]) * words + word] = value;
}

inline uint projected_word(
    device const uint* expansion, int row, uint words, uint word)
{
    return row < 0 ? 0 : expansion[uint(row) * words + word];
}

// Each thread detects a single nonzero residual relation. Compact one SIMD
// group's booleans to a bitmap word, retaining the precise filtration order.
kernel void filter_triangles(
    device const int2* edges [[buffer(0)]],
    device const int* rank [[buffer(1)]],
    device const int2* relation [[buffer(2)]],
    device const int* expansion_row [[buffer(3)]],
    device const uint* expansion [[buffer(4)]],
    device const int* counters [[buffer(5)]],
    device uint* mask [[buffer(6)]],
    constant uint& n [[buffer(7)]],
    constant uint& words [[buffer(8)]],
    constant uint& first [[buffer(9)]],
    constant uint& length [[buffer(10)]],
    constant uint& residual [[buffer(11)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    bool nonzero = false;
    if (tid < length && counters[0] != int(residual)) {
        const int e = int(first + tid / n);
        const uint k = tid % n;
        const int2 uv = edges[e];
        const int a = rank[uv.x * n + k];
        const int b = rank[uv.y * n + k];
        const int2 side = relation[e];
        if (a >= 0 && b >= 0 && a < e && b < e && (a != side.x || b != side.y)) {
            const int i = expansion_row[e];
            const int j = expansion_row[a];
            const int l = expansion_row[b];
            if (i == j || i == l || j == l) {
                const int left = i == j ? l : (i == l ? j : i);
                for (uint w = 0; left >= 0 && w < words; ++w) {
                    if (projected_word(expansion, left, words, w)) {
                        nonzero = true;
                        break;
                    }
                }
            } else {
                for (uint w = 0; w < words; ++w) {
                    if (projected_word(expansion, i, words, w)
                        ^ projected_word(expansion, j, words, w)
                        ^ projected_word(expansion, l, words, w)) {
                        nonzero = true;
                        break;
                    }
                }
            }
        }
    }
    // Apple Silicon SIMD group width is 32. Adding disjoint powers of two
    // is a bitmap OR without atomics.
    const uint flags = simd_sum(nonzero ? 1u << lane : 0u);
    if (lane == 0) {
        mask[tid / 32] = flags;
    }
}

inline int highest_bit(uint x, uint word)
{
    return x ? int(32 * word + 31 - clz(x)) : -1;
}

kernel void reduce_residual(
    device const int2* edges [[buffer(0)]],
    device const int* rank [[buffer(1)]],
    device const int* expansion_row [[buffer(2)]],
    device const uint* expansion [[buffer(3)]],
    device const uint* mask [[buffer(4)]],
    device uint* reduced [[buffer(5)]],
    device uint* work [[buffer(6)]],
    device uint* new_pivots [[buffer(7)]],
    device int* death [[buffer(8)]],
    device int* counters [[buffer(9)]],
    constant uint& n [[buffer(10)]],
    constant uint& words [[buffer(11)]],
    constant uint& first [[buffer(12)]],
    constant uint& mask_words [[buffer(13)]],
    constant uint& residual [[buffer(14)]],
    uint lane [[thread_index_in_simdgroup]])
{
    int killed = simd_broadcast_first(lane == 0 ? counters[0] : 0);
    const int prior = killed;
    uint visited = 0;
    uint xors = 0;
    for (uint col = lane; col < words; col += 32) {
        new_pivots[col] = 0;
    }
    for (uint w = 0; w < mask_words && killed < int(residual); ++w) {
        uint candidates = mask[w];
        while (candidates && killed < int(residual)) {
            const uint bit = ctz(candidates);
            candidates &= candidates - 1;
            const uint offset = w * 32 + bit;
            const uint e = first + offset / n;
            const uint k = offset % n;
            const int2 uv = edges[e];
            const int a = rank[uv.x * n + k];
            const int b = rank[uv.y * n + k];
            const int i = expansion_row[e];
            const int j = expansion_row[a];
            const int l = expansion_row[b];
            for (uint col = lane; col < words; col += 32) {
                work[col] = projected_word(expansion, i, words, col)
                          ^ projected_word(expansion, j, words, col)
                          ^ projected_word(expansion, l, words, col);
            }

            ++visited;
            for (;;) {
                int local = -1;
                for (uint col = lane; col < words; col += 32) {
                    local = max(local, highest_bit(work[col] & new_pivots[col], col));
                }
                const int pivot = simd_max(local);
                if (pivot < 0) {
                    break;
                }
                for (uint col = lane; col < words; col += 32) {
                    work[col] ^= reduced[uint(pivot) * words + col];
                }
                xors += xors < 0x7fffffff;
            }

            int local = -1;
            for (uint col = lane; col < words; col += 32) {
                local = max(local, highest_bit(work[col], col));
            }
            const int pivot = simd_max(local);
            if (pivot >= 0) {
                for (uint col = lane; col < words; col += 32) {
                    reduced[uint(pivot) * words + col] = work[col];
                }
                const uint word = uint(pivot) / 32;
                if (lane == word % 32) {
                    new_pivots[word] |= 1u << (uint(pivot) % 32);
                }
                if (lane == 0) {
                    death[pivot] = int(e);
                }
                ++killed;
            }
        }
    }
    if (lane == 0) {
        counters[0] = killed;
        counters[1] += int(visited);
        // Counter saturation only changes diagnostic metadata.
        counters[2] += int(min(xors, uint(0x7fffffff - counters[2])));
        counters[3] = killed - prior;
    }
}

// Quotient the expansion space by the pivots paired in this completed tile.
// Subsequent triangles already arrive reduced by all earlier tiles. Within
// each row, eliminating the greatest paired coordinate decreases the pivot
// monotonically. Each SIMD group owns one independent expansion row.
kernel void normalize_expansion(
    device uint* expansion [[buffer(0)]],
    device const uint* reduced [[buffer(1)]],
    device const uint* new_pivots [[buffer(2)]],
    device const int* counters [[buffer(3)]],
    constant uint& words [[buffer(4)]],
    constant uint& residual [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (counters[3] == 0 || counters[0] == int(residual)) {
        return;
    }
    const uint row = (tid / 32) * words;
    for (;;) {
        int local = -1;
        for (uint col = lane; col < words; col += 32) {
            local = max(local, highest_bit(expansion[row + col] & new_pivots[col], col));
        }
        const int pivot = simd_max(local);
        if (pivot < 0) {
            break;
        }
        for (uint col = lane; col < words; col += 32) {
            expansion[row + col] ^= reduced[uint(pivot) * words + col];
        }
    }
}
