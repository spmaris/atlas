use atlas_core::TokenId;

use super::parked::{ParkedConversation, reserve};
use super::parking::{Cut, LONG_CONVERSATION_TOKENS, Parking, usable_cut};
use crate::ParkingError;

fn ids(values: &[u64]) -> Vec<TokenId> {
    values.iter().map(|value| TokenId::new(*value)).collect()
}

#[test]
fn a_prompt_goes_on_at_the_end_or_at_the_mark_and_nowhere_else() {
    let held = ids(&[1, 2, 3, 4, 5]);
    let cut = |mark, prompt: &[u64]| usable_cut(&held, mark, &ids(prompt));
    assert_eq!(cut(Some(3), &[1, 2, 3, 4, 5, 6]), Some(Cut::Whole(5)));
    assert_eq!(cut(None, &[1, 2, 3, 4, 5, 6]), Some(Cut::Whole(5)));
    assert_eq!(cut(Some(3), &[1, 2, 3, 9]), Some(Cut::Mark(3)));
    // The same tokens again leave nothing to read after the end.
    assert_eq!(cut(Some(3), &[1, 2, 3, 4, 5]), Some(Cut::Mark(3)));
    assert_eq!(cut(Some(3), &[1, 2, 3]), None);
    assert_eq!(cut(Some(3), &[1, 2, 9, 4]), None);
    assert_eq!(cut(None, &[1, 2, 3, 9]), None);
    assert_eq!(cut(Some(9), &[1, 2, 3, 9]), None);
}

#[test]
fn host_memory_that_cannot_be_had_is_an_error() {
    match reserve(u64::MAX / 2 + 1) {
        Err(ParkingError::HostMemory { bytes, .. }) => assert_eq!(bytes, u64::MAX / 2 + 1),
        Err(other) => panic!("expected the host memory error, got {other}"),
        Ok(_) => panic!("reserved more than the address space"),
    }
}

const LONG: usize = LONG_CONVERSATION_TOKENS;
/// Bytes every conversation takes here, whatever its length.
const EACH: u64 = 1 << 20;

/// A full store of conversations of these lengths, the least recently used first.
fn full(lengths: &[usize]) -> Parking {
    let mut parking = Parking::new(EACH * lengths.len() as u64);
    for length in lengths {
        parking.parked.push_back(ParkedConversation {
            ids: ids(&vec![1; *length]),
            mark: None,
            ngram_ids: Vec::new(),
            bytes: vec![0; EACH as usize - length * size_of::<TokenId>()],
        });
    }
    parking
}

fn lengths(parking: &Parking) -> Vec<usize> {
    parking.parked.iter().map(|one| one.ids.len()).collect()
}

#[test]
fn a_side_request_at_the_full_limit_leaves_every_long_conversation() {
    let mut parking = full(&[LONG, LONG + 1, LONG + 2]);
    for short in [1, 500, LONG - 1] {
        match parking.make_room(short, EACH, 0) {
            Err(ParkingError::LongOnesStay {
                needed,
                long,
                limit,
            }) => assert_eq!((needed, long, limit), (EACH, 3 * EACH, 3 * EACH)),
            other => panic!("expected the short one to be refused, got {other:?}"),
        }
        assert_eq!(lengths(&parking), [LONG, LONG + 1, LONG + 2]);
    }
    // One that cannot fit even without the short ones leaves those too.
    let mut parking = full(&[7, LONG, LONG]);
    assert!(parking.make_room(5, 2 * EACH, 0).is_err());
    assert_eq!(lengths(&parking), [7, LONG, LONG]);
}

#[test]
fn short_conversations_go_first_and_the_least_recently_used_of_them() {
    let mut parking = full(&[LONG, 10, LONG + 1, 11, 12]);
    for (newcomer, left) in [
        (13, vec![LONG, LONG + 1, 11, 12]),
        (LONG, vec![LONG, LONG + 1, 11, 12]),
    ] {
        assert!(parking.make_room(newcomer, EACH, 0).is_ok());
        assert_eq!(lengths(&parking), left);
    }
    assert!(parking.make_room(LONG, 2 * EACH, 0).is_ok());
    assert_eq!(lengths(&parking), [LONG, LONG + 1, 12]);
}

#[test]
fn long_conversations_go_least_recently_used_first_for_a_long_one() {
    let mut parking = full(&[LONG + 1, LONG + 2, LONG + 3]);
    assert!(parking.make_room(LONG, EACH, 0).is_ok());
    assert_eq!(lengths(&parking), [LONG + 2, LONG + 3]);
}

#[test]
fn a_conversation_of_exactly_the_limit_length_is_long() {
    assert_eq!(LONG, 4096);
    // As a newcomer it may displace a long one, and parked it outlives a short one.
    let mut parking = full(&[LONG + 1, LONG + 2]);
    assert!(parking.make_room(4096, EACH, 0).is_ok());
    assert_eq!(lengths(&parking), [LONG + 2]);
    let mut parking = full(&[4096, 4095]);
    assert!(parking.make_room(1, EACH, 0).is_ok());
    assert_eq!(lengths(&parking), [4096]);
}
