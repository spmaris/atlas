use crate::{
    ActivationQuantizationExecutionBackend, Bf16RoundingExecutionBackend,
    BlockScaledFp8LinearBackend, BoundedF32ReadbackBackend, CompressorPoolExecutionBackend,
    DeviceCopyExecutionBackend, EmbeddingExecutionBackend, GatedProductExecutionBackend,
    HadamardFp4ExecutionBackend, HyperConnectionExecutionBackend, IndexerScoreExecutionBackend,
    KvFakeQuantizationExecutionBackend, LinearExecutionBackend, MultiplyExecutionBackend,
    OverlappedCompressorPoolExecutionBackend, PackedF4ExecutionBackend,
    PrefixAttentionExecutionBackend, ResidualExecutionBackend, RmsNormalizationExecutionBackend,
    RotaryExecutionBackend, RouterScoreReadbackBackend, RowGatherExecutionBackend,
    ScaleExecutionBackend, SiluExecutionBackend, SingleTokenAttentionExecutionBackend,
    SinkAttentionExecutionBackend, TailRotaryExecutionBackend,
    UnweightedRmsNormalizationExecutionBackend,
};

pub trait ModelBackend:
    ActivationQuantizationExecutionBackend
    + Bf16RoundingExecutionBackend
    + BlockScaledFp8LinearBackend
    + BoundedF32ReadbackBackend
    + CompressorPoolExecutionBackend
    + DeviceCopyExecutionBackend
    + EmbeddingExecutionBackend
    + GatedProductExecutionBackend
    + HadamardFp4ExecutionBackend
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
    + RowGatherExecutionBackend
    + ScaleExecutionBackend
    + SiluExecutionBackend
    + SingleTokenAttentionExecutionBackend
    + SinkAttentionExecutionBackend
    + TailRotaryExecutionBackend
    + UnweightedRmsNormalizationExecutionBackend
{
}

impl<T> ModelBackend for T where
    T: ActivationQuantizationExecutionBackend
        + Bf16RoundingExecutionBackend
        + BlockScaledFp8LinearBackend
        + BoundedF32ReadbackBackend
        + CompressorPoolExecutionBackend
        + DeviceCopyExecutionBackend
        + EmbeddingExecutionBackend
        + GatedProductExecutionBackend
        + HadamardFp4ExecutionBackend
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
        + RowGatherExecutionBackend
        + ScaleExecutionBackend
        + SiluExecutionBackend
        + SingleTokenAttentionExecutionBackend
        + SinkAttentionExecutionBackend
        + TailRotaryExecutionBackend
        + UnweightedRmsNormalizationExecutionBackend
{
}
