use crate::{
    ActivationQuantizationExecutionBackend, AsyncF32ReadbackBackend, Bf16RoundingExecutionBackend,
    BlockScaledE2m1LinearBackend, BlockScaledFp8LinearBackend, BoundedF32ReadbackBackend,
    CompressorPoolExecutionBackend, DeviceCopyExecutionBackend, EmbeddingExecutionBackend,
    GatedDeltaNetExecutionBackend, GatedProductExecutionBackend, GluLinearGatedAddBackend,
    GroupedAttentionExecutionBackend, HadamardFp4ExecutionBackend, HostCopyBackend,
    HostRowsBackend, HyperConnectionExecutionBackend, IndexerScoreExecutionBackend,
    KvFakeQuantizationExecutionBackend, LinearExecutionBackend,
    LowRankHyperConnectionExecutionBackend, MultiplyExecutionBackend,
    NgramEmbeddingExecutionBackend, OverlappedCompressorPoolExecutionBackend,
    PackedF4ExecutionBackend, PackedRoutedExpertsBackend, PrefixAttentionExecutionBackend,
    Qwen4RowsBackend, ResidualExecutionBackend, RmsNormalizationExecutionBackend,
    RotaryExecutionBackend, RoundedElementwiseExecutionBackend, RouterScoreReadbackBackend,
    RowAccumulationExecutionBackend, RowGatherExecutionBackend, ScaleExecutionBackend,
    SequentialLinearExecutionBackend, SequentialLinearGroupBackend, SiluExecutionBackend,
    SingleTokenAttentionExecutionBackend, SinkAttentionExecutionBackend,
    TailRotaryExecutionBackend, UnweightedRmsNormalizationExecutionBackend,
};

pub trait ModelBackend:
    ActivationQuantizationExecutionBackend
    + AsyncF32ReadbackBackend
    + Bf16RoundingExecutionBackend
    + BlockScaledFp8LinearBackend
    + BoundedF32ReadbackBackend
    + CompressorPoolExecutionBackend
    + DeviceCopyExecutionBackend
    + EmbeddingExecutionBackend
    + GatedProductExecutionBackend
    + HadamardFp4ExecutionBackend
    + HostCopyBackend
    + HostRowsBackend
    + HyperConnectionExecutionBackend
    + IndexerScoreExecutionBackend
    + KvFakeQuantizationExecutionBackend
    + LinearExecutionBackend
    + MultiplyExecutionBackend
    + OverlappedCompressorPoolExecutionBackend
    + PackedF4ExecutionBackend
    + PrefixAttentionExecutionBackend
    + ResidualExecutionBackend
    + RmsNormalizationExecutionBackend
    + RotaryExecutionBackend
    + RouterScoreReadbackBackend
    + RowAccumulationExecutionBackend
    + RowGatherExecutionBackend
    + ScaleExecutionBackend
    + SiluExecutionBackend
    + SingleTokenAttentionExecutionBackend
    + SinkAttentionExecutionBackend
    + TailRotaryExecutionBackend
    + UnweightedRmsNormalizationExecutionBackend
    + GatedDeltaNetExecutionBackend
    + GroupedAttentionExecutionBackend
    + LowRankHyperConnectionExecutionBackend
    + NgramEmbeddingExecutionBackend
    + RoundedElementwiseExecutionBackend
    + SequentialLinearExecutionBackend
    + SequentialLinearGroupBackend
    + GluLinearGatedAddBackend
    + BlockScaledE2m1LinearBackend
    + PackedRoutedExpertsBackend
    + Qwen4RowsBackend
{
}

impl<T> ModelBackend for T where
    T: ActivationQuantizationExecutionBackend
        + AsyncF32ReadbackBackend
        + Bf16RoundingExecutionBackend
        + BlockScaledFp8LinearBackend
        + BoundedF32ReadbackBackend
        + CompressorPoolExecutionBackend
        + DeviceCopyExecutionBackend
        + EmbeddingExecutionBackend
        + GatedProductExecutionBackend
        + HadamardFp4ExecutionBackend
        + HostCopyBackend
        + HostRowsBackend
        + HyperConnectionExecutionBackend
        + IndexerScoreExecutionBackend
        + KvFakeQuantizationExecutionBackend
        + LinearExecutionBackend
        + MultiplyExecutionBackend
        + OverlappedCompressorPoolExecutionBackend
        + PackedF4ExecutionBackend
        + PrefixAttentionExecutionBackend
        + ResidualExecutionBackend
        + RmsNormalizationExecutionBackend
        + RotaryExecutionBackend
        + RouterScoreReadbackBackend
        + RowAccumulationExecutionBackend
        + RowGatherExecutionBackend
        + ScaleExecutionBackend
        + SiluExecutionBackend
        + SingleTokenAttentionExecutionBackend
        + SinkAttentionExecutionBackend
        + TailRotaryExecutionBackend
        + UnweightedRmsNormalizationExecutionBackend
        + GatedDeltaNetExecutionBackend
        + GroupedAttentionExecutionBackend
        + LowRankHyperConnectionExecutionBackend
        + NgramEmbeddingExecutionBackend
        + RoundedElementwiseExecutionBackend
        + SequentialLinearExecutionBackend
        + SequentialLinearGroupBackend
        + GluLinearGatedAddBackend
        + BlockScaledE2m1LinearBackend
        + BlockScaledE2m1LinearBackend
        + PackedRoutedExpertsBackend
        + Qwen4RowsBackend
{
}
