use crate::serve::prompt_plan::{
    FAST_LINEAR_ROWS, LARGE_CHUNK_ROWS, MIN_PROMPT_ROWS, Reader, next_read,
};

fn readers(totals: &[usize]) -> Vec<Reader> {
    let new = |(slot, total): (usize, &usize)| Reader {
        slot,
        read: 0,
        total: *total,
    };
    totals.iter().enumerate().map(new).collect()
}

/// Every read until all prompts are in, those in front of the line first.
fn reads(mut readers: Vec<Reader>, room: usize, chunk: usize) -> Vec<Vec<(usize, usize)>> {
    let mut out = Vec::new();
    while !readers.is_empty() {
        let read = next_read(&readers, room, chunk);
        assert!(!read.is_empty(), "{readers:?} are stuck");
        for (slot, rows) in &read {
            for reader in &mut readers {
                if reader.slot == *slot {
                    reader.read += rows;
                }
            }
        }
        readers.retain(|reader| reader.read < reader.total);
        out.push(read);
    }
    out
}

#[test]
fn a_lone_prompt_is_read_in_whole_chunks() {
    for (chunk, total, expected) in [
        (512, 5, vec![5]),
        (512, 300, vec![300]),
        (512, 512, vec![512]),
        (512, 520, vec![512, 8]),
        (512, 1100, vec![512, 512, 76]),
        (1024, 520, vec![520]),
        (1024, 1030, vec![1024, 6]),
        (1024, 1100, vec![1024, 76]),
    ] {
        let rows: Vec<usize> = reads(readers(&[total]), chunk, chunk)
            .iter()
            .map(|read| read[0].1)
            .collect();
        assert_eq!(rows, expected, "{total} rows in chunks of {chunk}");
    }
}

#[test]
fn short_prompts_share_a_chunk_in_the_order_they_came() {
    assert_eq!(
        reads(readers(&[200, 200, 200, 200]), 512, 512),
        [vec![(0, 200), (1, 200), (2, 112)], vec![(2, 88), (3, 200)]]
    );
    let mut turned = readers(&[200, 400]);
    turned.reverse();
    assert_eq!(next_read(&turned, 512, 512), [(0, 112), (1, 400)]);
}

/// The kind of kernels a chunk of `rows` rows runs.
fn kind(rows: usize) -> usize {
    usize::from(rows >= FAST_LINEAR_ROWS) + usize::from(rows >= LARGE_CHUNK_ROWS)
}

#[test]
fn every_row_is_read_in_the_kind_of_chunk_it_has_alone() {
    let totals = [
        30, 520, 64, 267, 1100, 63, 575, 576, 1, 129, 16, 17, 528, 3, 20, 20, 5, 1030, 2100,
    ];
    let sizes = [
        (128, 512),
        (256, 512),
        (512, 512),
        (256, 1024),
        (1024, 1024),
    ];
    for (room, chunk) in sizes {
        let mut seen = [0; 19];
        for read in reads(readers(&totals), room, chunk) {
            let rows: usize = read.iter().map(|(_, rows)| rows).sum();
            assert!(rows <= room, "{read:?} in {room} of {chunk}");
            for (slot, taken) in &read {
                let (total, from) = (totals[*slot], seen[*slot]);
                let alone = |row: usize| kind((total - row / chunk * chunk).min(chunk));
                assert_eq!(alone(from), kind(rows), "{read:?} in {room} of {chunk}");
                assert_eq!(
                    alone(from + taken - 1),
                    kind(rows),
                    "{read:?} in {room} of {chunk}"
                );
                seen[*slot] += taken;
            }
        }
        assert_eq!(seen, totals);
    }
}

#[test]
fn short_ends_of_one_kind_share_a_read_whole() {
    let line = readers(&[19, 5, 20, 300, 19, 11, 40, 1]);
    assert_eq!(next_read(&line, 512, 512), [(0, 19), (2, 20), (4, 19)]);
    assert_eq!(next_read(&line[1..], 512, 512), [(1, 5), (5, 11)]);
    let mut late = readers(&[532, 25]);
    late[0].read = 512;
    assert_eq!(next_read(&late, 256, 512), [(0, 20), (1, 25)]);
}

#[test]
fn a_prompt_is_not_given_the_last_few_rows_of_a_chunk() {
    for left in 1..=5 {
        let read = next_read(&readers(&[256 - left, 200]), 256, 512);
        let expected = match left < MIN_PROMPT_ROWS {
            true => vec![(0, 256 - left)],
            false => vec![(0, 256 - left), (1, left)],
        };
        assert_eq!(read, expected, "{left} rows left");
    }
    // Nor when only a few of its own rows could go without leaving too few.
    assert_eq!(next_read(&readers(&[190, 67]), 256, 512), [(0, 190)]);
}
