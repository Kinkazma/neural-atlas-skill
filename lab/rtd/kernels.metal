#include <metal_stdlib>
using namespace metal;

// One SIMD group per pair. Direct differences avoid inner-product cancellation.
// Each group either writes both symmetric locations or skips the whole pair.
kernel void paired_distances(
    device const float* points [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    constant uint& channels [[buffer(3)]],
    uint id [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]])
{
    const uint pair = id / width;
    const uint i = pair / size;
    const uint j = pair % size;
    if (i > j) {
        return;
    }
    float total = 0.0f;
    for (uint k = lane; k < channels; k += width) {
        const float delta = points[i * channels + k] - points[j * channels + k];
        total = fma(delta, delta, total);
    }
    const float distance = sqrt(simd_sum(total));
    if (lane == 0) {
        output[pair] = distance;
        output[j * size + i] = distance;
    }
}

inline bool later_edge(float w, uint a, uint b, float ew, uint i, uint j)
{
    return w > ew || (w == ew && (a > i || (a == i && b > j)));
}

// For each finite edge, find the first finite coface of dimension 2 ordered
// by weight and lexicographic vertices. A mutual edge/triangle match is an
// apparent pair in the same order, hence a zero-length H1 interval.
// Output: lowest third-vertex index at the earliest coface, or -1 if unpaired.
kernel void apparent_edge_triangle_pairs(
    device const float* weights [[buffer(0)]],
    device int* partners [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    const uint i = id / size;
    const uint j = id % size;
    partners[id] = -1;
    const float edge = weights[id];
    if (i >= j || !isfinite(edge)) {
        return;
    }
    float earliest = INFINITY;
    uint k_first = size;
    for (uint k = 0; k < size; ++k) {
        if (k == i || k == j) {
            continue;
        }
        const float weight = max(edge, max(weights[i * size + k], weights[j * size + k]));
        if (weight < earliest) {
            earliest = weight;
            k_first = k;
            if (weight == edge) {
                break;
            }
        }
    }
    if (k_first == size || earliest != edge) {
        return;
    }
    if (later_edge(weights[i * size + k_first], min(i, k_first), max(i, k_first), edge, i, j)
        || later_edge(weights[j * size + k_first], min(j, k_first), max(j, k_first), edge, i, j)) {
        return;
    }
    partners[id] = int(k_first);
}

// Assemble the exact graph on float32-normalized weights. No least-path closure
// and no conversion between absent (+infinity) and zero-weight edges.
kernel void assemble_filtration(
    device const float* first [[buffer(0)]],
    device const float* second [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    constant uint& cone [[buffer(4)]],
    uint id [[thread_position_in_grid]])
{
    const uint dim = 2 * size + cone;
    const uint row = id / dim;
    const uint col = id % dim;
    const uint i = min(row, col);
    const uint j = max(row, col);
    float weight;
    if (i == j) {
        weight = 0.0f;
    } else if (j == 2 * size) {
        weight = i < size ? 0.0f : INFINITY;
    } else if (j < size) {
        weight = cone ? first[i * size + j] : 0.0f;
    } else if (i >= size) {
        const uint edge = (i - size) * size + (j - size);
        weight = min(first[edge], second[edge]);
    } else {
        const uint k = j - size;
        const bool present = cone ? i <= k : i >= k;
        weight = present ? first[i * size + k] : INFINITY;
    }
    output[id] = weight;
}
