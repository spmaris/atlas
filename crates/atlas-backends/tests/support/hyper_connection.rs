#![allow(dead_code)]
use atlas_backends::*;

pub fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{e:?}"),
    }
}

#[derive(Clone, Debug)]
pub struct Fixture {
    pub name: String,
    pub streams: usize,
    pub hidden: usize,
    pub iterations: u32,
    pub norm_eps: f32,
    pub hc_eps: f32,
    pub x: Vec<f32>,
    pub hc_fn: Vec<f32>,
    pub base: Vec<f32>,
    pub scale: Vec<f32>,
    pub sublayer: Vec<f32>,
    pub head_fn: Vec<f32>,
    pub head_base: Vec<f32>,
    pub head_scale: Vec<f32>,
}

impl Fixture {
    pub fn mix(&self) -> usize {
        (self.streams + 2) * self.streams
    }
    pub fn flat(&self) -> usize {
        self.streams * self.hidden
    }
    pub fn geometry(&self) -> HyperConnectionGeometry {
        ok(HyperConnectionGeometry::new(
            self.streams as u64,
            self.hidden as u64,
            self.iterations,
            self.norm_eps,
            self.hc_eps,
        ))
    }
    pub fn collapse_geometry(&self) -> StreamCollapseGeometry {
        ok(StreamCollapseGeometry::new(
            self.streams as u64,
            self.hidden as u64,
            self.norm_eps,
            self.hc_eps,
        ))
    }
}

pub fn values(seed: u64, count: usize, amplitude: f32) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u64 << 24) as f32);
            (unit * 2.0 - 1.0) * amplitude
        })
        .collect()
}

pub fn random_fixture(name: &str, streams: usize, hidden: usize, iterations: u32) -> Fixture {
    let mix = (streams + 2) * streams;
    let flat = streams * hidden;
    let seed = (streams * 1000 + hidden) as u64;
    Fixture {
        name: name.to_owned(),
        streams,
        hidden,
        iterations,
        norm_eps: 1e-6,
        hc_eps: 1e-6,
        x: values(seed + 1, flat, 2.0),
        hc_fn: values(seed + 2, mix * flat, 0.3),
        base: values(seed + 3, mix, 0.5),
        scale: vec![0.7, 0.9, 1.3],
        sublayer: values(seed + 4, hidden, 1.5),
        head_fn: values(seed + 5, streams * flat, 0.3),
        head_base: values(seed + 6, streams, 0.5),
        head_scale: vec![0.8],
    }
}

/// Every long dot product has a discriminating fixture: with `hidden = 128`
/// and two streams the flattened width is two blocks, and block 0 loses its
/// ones against `1e8` while a sequential sum would not.
pub fn block_order_fixture() -> Fixture {
    let (streams, hidden) = (2, 128);
    let flat = streams * hidden;
    let mix = (streams + 2) * streams;
    let mut x = vec![1.0_f32; flat];
    x[0] = 1e4;
    // Row 0 products are 1e8 (block 0) and -1e8 (block 1) among ones: blocked
    // partials lose the ones and cancel to 0, a sequential sum keeps 127 of
    // them. The squares are 1e8 plus ones, then only ones, so the mean differs
    // too.
    let mut hc_fn = vec![0.0_f32; mix * flat];
    for value in hc_fn.iter_mut().take(flat) {
        *value = 1.0;
    }
    hc_fn[0] = 1e4;
    hc_fn[128] = -1e8;
    let mut head_fn = vec![0.0_f32; streams * flat];
    for value in head_fn.iter_mut().take(flat) {
        *value = 1.0;
    }
    head_fn[0] = 1e4;
    head_fn[128] = -1e8;
    Fixture {
        name: "block_order".to_owned(),
        streams,
        hidden,
        iterations: 3,
        norm_eps: 1e-6,
        hc_eps: 1e-6,
        x,
        hc_fn,
        base: vec![0.1; mix],
        scale: vec![1e4, 1.0, 1.0],
        sublayer: values(11, hidden, 1.0),
        head_fn,
        head_base: vec![0.1; streams],
        head_scale: vec![1e4],
    }
}

/// `hc_fn = 0` and `base = 0`: `pre = 0.5 + eps`, `post = 1` and a uniform
/// `comb`, so the result is analytic.
pub fn zero_weight_fixture() -> Fixture {
    let (streams, hidden) = (2, 2);
    let mix = (streams + 2) * streams;
    Fixture {
        name: "zero_weights".to_owned(),
        streams,
        hidden,
        iterations: 20,
        norm_eps: 1e-6,
        hc_eps: 1e-6,
        x: vec![1.0, 2.0, 3.0, 5.0],
        hc_fn: vec![0.0; mix * streams * hidden],
        base: vec![0.0; mix],
        scale: vec![1.0, 1.0, 1.0],
        sublayer: vec![3.0, 5.0],
        head_fn: vec![0.0; streams * streams * hidden],
        head_base: vec![0.0; streams],
        head_scale: vec![1.0],
    }
}

pub fn all_fixtures() -> Vec<Fixture> {
    vec![
        zero_weight_fixture(),
        random_fixture("s2_d3", 2, 3, 20),
        random_fixture("s4_d32_one_block", 4, 32, 20),
        random_fixture("s3_d43_partial_block", 3, 43, 7),
        random_fixture("s4_d40_two_blocks", 4, 40, 20),
        random_fixture("s2_d5_one_iteration", 2, 5, 1),
        random_fixture("s2_d5_two_iterations", 2, 5, 2),
        random_fixture("s4_d33_partial_second_block", 4, 33, 20),
        block_order_fixture(),
    ]
}

pub fn dot_blocked(a: &[f32], b: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (chunk_a, chunk_b) in a.chunks(128).zip(b.chunks(128)) {
        let mut partial = 0.0_f32;
        for (x, y) in chunk_a.iter().zip(chunk_b.iter()) {
            partial += x * y;
        }
        total += partial;
    }
    total
}

pub fn dot_sequential(a: &[f32], b: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (x, y) in a.iter().zip(b.iter()) {
        total += x * y;
    }
    total
}

fn rsqrt(x: f32) -> f32 {
    1.0 / x.sqrt()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub struct Coefficients {
    pub pre: Vec<f32>,
    pub post: Vec<f32>,
    pub comb: Vec<f32>,
}

pub fn oracle_split(
    mixes: &[f32],
    scale: &[f32],
    base: &[f32],
    hc: usize,
    iterations: u32,
    eps: f32,
) -> Coefficients {
    let pre: Vec<f32> = (0..hc)
        .map(|j| sigmoid(mixes[j] * scale[0] + base[j]) + eps)
        .collect();
    let post: Vec<f32> = (0..hc)
        .map(|j| 2.0 * sigmoid(mixes[j + hc] * scale[1] + base[j + hc]))
        .collect();
    let mut comb = vec![0.0_f32; hc * hc];
    for j in 0..hc {
        for k in 0..hc {
            let index = j * hc + k + 2 * hc;
            comb[j * hc + k] = mixes[index] * scale[2] + base[index];
        }
    }
    for j in 0..hc {
        let row = &mut comb[j * hc..(j + 1) * hc];
        let row_max = row.iter().fold(f32::NEG_INFINITY, |acc, v| acc.max(*v));
        for value in row.iter_mut() {
            *value = (*value - row_max).exp();
        }
        let mut row_sum = 0.0_f32;
        for value in row.iter() {
            row_sum += *value;
        }
        for value in row.iter_mut() {
            *value = *value / row_sum + eps;
        }
    }
    columns(&mut comb, hc, eps);
    for _ in 0..iterations.saturating_sub(1) {
        for j in 0..hc {
            let row = &mut comb[j * hc..(j + 1) * hc];
            let mut row_sum = 0.0_f32;
            for value in row.iter() {
                row_sum += *value;
            }
            for value in row.iter_mut() {
                *value /= row_sum + eps;
            }
        }
        columns(&mut comb, hc, eps);
    }
    Coefficients { pre, post, comb }
}

fn columns(comb: &mut [f32], hc: usize, eps: f32) {
    for k in 0..hc {
        let mut col_sum = 0.0_f32;
        for j in 0..hc {
            col_sum += comb[j * hc + k];
        }
        for j in 0..hc {
            comb[j * hc + k] /= col_sum + eps;
        }
    }
}

pub fn ordered_stream_sum(pre: &[f32], streams: &[f32], hidden: usize) -> Vec<f32> {
    (0..hidden)
        .map(|d| {
            let mut sum = 0.0_f32;
            for (h, weight) in pre.iter().enumerate() {
                sum += weight * streams[h * hidden + d];
            }
            sum
        })
        .collect()
}

pub fn oracle_pre(f: &Fixture) -> (Vec<f32>, Vec<f32>) {
    let mean = dot_blocked(&f.x, &f.x) / f.x.len() as f32;
    let factor = rsqrt(mean + f.norm_eps);
    let mixes: Vec<f32> = (0..f.mix())
        .map(|i| dot_blocked(&f.hc_fn[i * f.flat()..(i + 1) * f.flat()], &f.x) * factor)
        .collect();
    let c = oracle_split(&mixes, &f.scale, &f.base, f.streams, f.iterations, f.hc_eps);
    let y = ordered_stream_sum(&c.pre, &f.x, f.hidden);
    let mut coefficients = c.pre.clone();
    coefficients.extend_from_slice(&c.post);
    coefficients.extend_from_slice(&c.comb);
    (y, coefficients)
}

pub fn oracle_post(
    sublayer: &[f32],
    residual: &[f32],
    coefficients: &[f32],
    streams: usize,
) -> Vec<f32> {
    let hidden = sublayer.len();
    let post = &coefficients[streams..2 * streams];
    let comb = &coefficients[2 * streams..];
    let mut out = vec![0.0_f32; streams * hidden];
    for k in 0..streams {
        for d in 0..hidden {
            let mut sum = 0.0_f32;
            for j in 0..streams {
                sum += comb[j * streams + k] * residual[j * hidden + d];
            }
            out[k * hidden + d] = post[k] * sublayer[d] + sum;
        }
    }
    out
}

pub fn oracle_head(f: &Fixture) -> Vec<f32> {
    let mean = dot_blocked(&f.x, &f.x) / f.x.len() as f32;
    let factor = rsqrt(mean + f.norm_eps);
    let mixes: Vec<f32> = (0..f.streams)
        .map(|h| dot_blocked(&f.head_fn[h * f.flat()..(h + 1) * f.flat()], &f.x))
        .collect();
    let pre: Vec<f32> = mixes
        .iter()
        .enumerate()
        .map(|(h, m)| sigmoid(m * factor * f.head_scale[0] + f.head_base[h]) + f.hc_eps)
        .collect();
    ordered_stream_sum(&pre, &f.x, f.hidden)
}

pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn upload<B: DeviceMemoryBackend>(backend: &mut B, values: &[f32]) -> B::Allocation {
    let bytes = f32_bytes(values);
    let mut allocation = ok(backend.allocate_device_bytes(bytes.len() as u64));
    ok(backend.populate_device_allocation_from_host(&mut allocation, 0, &bytes));
    allocation
}

fn view<A: DeviceAllocation>(allocation: &A, bytes: u64) -> DeviceAllocationView<'_, A> {
    ok(DeviceAllocationView::new(allocation, 0, bytes))
}

fn read<B: BoundedF32ReadbackBackend>(
    backend: &mut B,
    allocation: &B::Allocation,
    count: usize,
) -> Vec<f32> {
    let mut out = vec![0.0; count];
    ok(backend.read_f32_slice(view(allocation, count as u64 * 4), &mut out));
    ok(backend.synchronize_f32_readback());
    out
}

pub fn evaluate_pre<B: HyperConnectionExecutionBackend + BoundedF32ReadbackBackend>(
    backend: &mut B,
    f: &Fixture,
) -> (Vec<f32>, Vec<f32>) {
    let g = f.geometry();
    let x = upload(backend, &f.x);
    let w = upload(backend, &f.hc_fn);
    let b = upload(backend, &f.base);
    let s = upload(backend, &f.scale);
    let mut y = ok(backend.allocate_device_bytes(g.hidden_bytes()));
    let mut c = ok(backend.allocate_device_bytes(g.coefficient_bytes()));
    ok(backend.synchronize_device_transfers());
    ok(backend.execute_hyper_connection_coefficients(
        view(&x, g.stream_bytes()),
        view(&w, g.weight_bytes()),
        view(&b, g.base_bytes()),
        view(&s, g.scale_bytes()),
        g,
        ok(DeviceAllocationViewMut::new(
            &mut c,
            0,
            g.coefficient_bytes(),
        )),
    ));
    ok(backend.synchronize_hyper_connection_coefficients());
    ok(backend.execute_hyper_connection_mix(
        view(&x, g.stream_bytes()),
        view(&c, g.coefficient_bytes()),
        g,
        ok(DeviceAllocationViewMut::new(&mut y, 0, g.hidden_bytes())),
    ));
    ok(backend.synchronize_hyper_connection_mix());
    let out = (
        read(backend, &y, f.hidden),
        read(backend, &c, g.coefficient_features() as usize),
    );
    for mut allocation in [x, w, b, s, y, c] {
        ok(backend.release_device_allocation(&mut allocation));
    }
    out
}

pub fn evaluate_post<B: HyperConnectionExecutionBackend + BoundedF32ReadbackBackend>(
    backend: &mut B,
    f: &Fixture,
    coefficients: &[f32],
) -> Vec<f32> {
    let g = f.geometry();
    let x = upload(backend, &f.sublayer);
    let r = upload(backend, &f.x);
    let c = upload(backend, coefficients);
    let mut y = ok(backend.allocate_device_bytes(g.stream_bytes()));
    ok(backend.synchronize_device_transfers());
    ok(backend.execute_hyper_connection_post(
        view(&x, g.hidden_bytes()),
        view(&r, g.stream_bytes()),
        view(&c, g.coefficient_bytes()),
        g,
        ok(DeviceAllocationViewMut::new(&mut y, 0, g.stream_bytes())),
    ));
    ok(backend.synchronize_hyper_connection_post());
    let out = read(backend, &y, f.flat());
    for mut allocation in [x, r, c, y] {
        ok(backend.release_device_allocation(&mut allocation));
    }
    out
}

pub fn evaluate_head<B: HyperConnectionExecutionBackend + BoundedF32ReadbackBackend>(
    backend: &mut B,
    f: &Fixture,
) -> Vec<f32> {
    let g = f.collapse_geometry();
    let x = upload(backend, &f.x);
    let w = upload(backend, &f.head_fn);
    let b = upload(backend, &f.head_base);
    let s = upload(backend, &f.head_scale);
    let mut y = ok(backend.allocate_device_bytes(g.output_bytes()));
    ok(backend.synchronize_device_transfers());
    ok(backend.execute_hyper_connection_head(
        view(&x, g.stream_bytes()),
        view(&w, g.weight_bytes()),
        view(&b, g.base_bytes()),
        view(&s, g.scale_bytes()),
        g,
        ok(DeviceAllocationViewMut::new(&mut y, 0, g.output_bytes())),
    ));
    ok(backend.synchronize_hyper_connection_head());
    let out = read(backend, &y, f.hidden);
    for mut allocation in [x, w, b, s, y] {
        ok(backend.release_device_allocation(&mut allocation));
    }
    out
}

pub fn same_bits(actual: &[f32], expected: &[f32], name: &str) {
    assert_eq!(actual.len(), expected.len(), "{name}");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "{name}[{index}]: {a} vs {e}");
    }
}

pub fn ulp_distance(a: f32, b: f32) -> u64 {
    fn key(v: f32) -> i64 {
        let bits = v.to_bits() as i32;
        if bits < 0 {
            i64::from(i32::MIN) - i64::from(bits)
        } else {
            i64::from(bits)
        }
    }
    (key(a) - key(b)).unsigned_abs()
}
