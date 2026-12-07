use crate::config::ModelArgs;
use crate::error::OracleError;
use crate::formats::bf16_to_f32;
use crate::ops::Weight;
use crate::safetensors::Checkpoint;

pub(crate) fn decode_float_tensor(dtype: &str, bytes: &[u8]) -> Vec<f32> {
    if dtype == "BF16" {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect()
    } else {
        let (chunks, _) = bytes.as_chunks::<4>();
        chunks.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }
}

pub(crate) fn read_floats(
    checkpoint: &Checkpoint,
    name: &str,
    shape: &[usize],
) -> Result<Vec<f32>, OracleError> {
    let dtype = checkpoint
        .expect(name, &["F32", "BF16"], shape)?
        .dtype
        .clone();
    let bytes = checkpoint.read_all(name)?;
    Ok(decode_float_tensor(&dtype, &bytes))
}

pub(crate) fn load_fp8(
    checkpoint: &Checkpoint,
    prefix: &str,
    out: usize,
    inp: usize,
) -> Result<Weight, OracleError> {
    let weight_name = format!("{prefix}.weight");
    let scale_name = format!("{prefix}.scale");
    checkpoint.expect(&weight_name, &["F8_E4M3"], &[out, inp])?;
    checkpoint.expect(
        &scale_name,
        &["F8_E8M0"],
        &[out.div_ceil(128), inp.div_ceil(128)],
    )?;
    Ok(Weight::Fp8 {
        out,
        inp,
        codes: checkpoint.read_all(&weight_name)?,
        scales: checkpoint.read_all(&scale_name)?,
    })
}

pub(super) fn load_fp4(
    checkpoint: &Checkpoint,
    prefix: &str,
    out: usize,
    inp: usize,
) -> Result<Weight, OracleError> {
    let weight_name = format!("{prefix}.weight");
    let scale_name = format!("{prefix}.scale");
    checkpoint.expect(&weight_name, &["I8"], &[out, inp / 2])?;
    checkpoint.expect(&scale_name, &["F8_E8M0"], &[out, inp / 32])?;
    Ok(Weight::Fp4 {
        out,
        inp,
        packed: checkpoint.read_all(&weight_name)?,
        scales: checkpoint.read_all(&scale_name)?,
    })
}

/// Binds and shape-checks the compressor / indexer tensors (headers only, no
/// data is read). They are unused at position 0 but must be present and
/// geometrically consistent.
pub(crate) fn check_compression_geometry(
    checkpoint: &Checkpoint,
    args: &ModelArgs,
    layer: usize,
    ratio: usize,
) -> Result<(), OracleError> {
    if ratio == 0 {
        return Ok(());
    }
    let coff = if ratio == 4 { 2 } else { 1 };
    let compressor = |prefix: &str, head_dim: usize| -> Result<(), OracleError> {
        checkpoint.expect(
            &format!("{prefix}.ape"),
            &["F32", "BF16"],
            &[ratio, coff * head_dim],
        )?;
        for projection in ["wkv", "wgate"] {
            checkpoint.expect(
                &format!("{prefix}.{projection}.weight"),
                &["BF16", "F32"],
                &[coff * head_dim, args.dim],
            )?;
        }
        checkpoint.expect(
            &format!("{prefix}.norm.weight"),
            &["BF16", "F32"],
            &[head_dim],
        )?;
        Ok(())
    };
    let base = format!("layers.{layer}.attn");
    compressor(&format!("{base}.compressor"), args.head_dim)?;
    if ratio == 4 {
        let indexer = format!("{base}.indexer");
        let wq_b_out = args.index_n_heads * args.index_head_dim;
        checkpoint.expect(
            &format!("{indexer}.wq_b.weight"),
            &["F8_E4M3"],
            &[wq_b_out, args.q_lora_rank],
        )?;
        checkpoint.expect(
            &format!("{indexer}.wq_b.scale"),
            &["F8_E8M0"],
            &[wq_b_out.div_ceil(128), args.q_lora_rank.div_ceil(128)],
        )?;
        checkpoint.expect(
            &format!("{indexer}.weights_proj.weight"),
            &["BF16", "F32"],
            &[args.index_n_heads, args.dim],
        )?;
        compressor(&format!("{indexer}.compressor"), args.index_head_dim)?;
    }
    Ok(())
}
