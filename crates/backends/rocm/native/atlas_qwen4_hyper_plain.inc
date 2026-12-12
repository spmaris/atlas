// Launch of the one-launch chain for the default (sequential) summation; included by atlas_qwen4_hyper.hip after
// atlas_qwen4_hyper_parallel.inc, inside its anonymous namespace.

// Takes exactly the single rows `launch_mix` would run fused (int8 down and up, F32/BF16 inject rows, BF16 norm).
// `taken` is false, with nothing launched, for any other shape.
int32_t launch_mix_chain_plain_if_taken(const MixRows& rows, uint32_t count, uint32_t dtype, bool seq_vector,
                                        const unsigned char* norm, const unsigned char* down, const unsigned char* up,
                                        const unsigned char* inject_weights, uint64_t streams, uint64_t hidden,
                                        uint64_t rank, float epsilon, uint32_t bf16, const float* down_scales,
                                        const float* up_scales, bool& taken) {
    const uint64_t width = streams * hidden;
    taken = count == 1u && dtype == 2u && down_scales != nullptr && seq_vector && rank > 0u &&
            streams <= kMixTileRows<2u> && mix_chain_taken<2u>(1u, rank, up, down_scales) &&
            atlas_q4_vector_rows(down, width, 1u) != 0u &&
            (inject_weights == nullptr || atlas_q4_vector_rows(inject_weights, width, 2u) != 0u);
    if (!taken) return 0;
    const uint32_t blocks = (rows.combine_x != nullptr ? mix_chain_grid(width, kChainBlock) : 0u) +
                            mix_chain_grid(width, kMixNormSlice) + (inject_weights != nullptr ? 1u : 0u) +
                            mix_chain_grid(rank, kChainTeams) + mix_chain_grid(hidden, kUpBlock / 32u);
    const uint32_t x_vector = atlas_q4_vector_rows(rows.x[0], hidden, 4u);
    return ATLAS_HIP_FLOW((mix_chain<2u, 3u, true>), dim3(blocks), dim3(kChainBlock), 0, nullptr, norm, down,
                            down_scales, up, up_scales, inject_weights, streams, hidden, rank, epsilon, bf16, x_vector,
                            1u, 1u, rows);
}
