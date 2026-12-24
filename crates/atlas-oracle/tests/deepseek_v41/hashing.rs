//! Constants and rows of the released model. Primes and multipliers are those
//! the official `engram.py` derives; the rows are its output for the classes
//! in `CLASSES`.
use atlas_oracle::deepseek_v41::config::EngramConfig;
use atlas_oracle::deepseek_v41::hashing::NgramHash;
use atlas_oracle::deepseek_v41::{DeepSeekV41Config, TokenClasses};
use atlas_oracle::error::OracleError;

use super::roles::released_config;

const VOCABULARY: u32 = 99_092;
const PRIMES: [[u64; 24]; 2] = [
    [
        16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183, 16000189,
        16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321, 16000339, 16000381,
        16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
    ],
    [
        16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627, 16000667,
        16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769, 16000781, 16000799,
        16000813, 16000819, 16000841, 16000877, 16000879, 16000889,
    ],
];
const MULTIPLIERS: [[u64; 4]; 2] = [
    [
        76632096046245,
        4839876093313,
        35959672319349,
        73987337458391,
    ],
    [
        67716810739261,
        51510806800915,
        30921347202721,
        82619226485591,
    ],
];
const CLASSES: [u32; 6] = [0, 5, 99_091, 12_345, 5, 77_777];
const ROWS: [(usize, [[u64; 24]; 2]); 3] = [
    (
        0,
        [
            [
                5702652, 24393184, 39183301, 61503783, 78984481, 90144770, 103724983, 121476532,
                131476717, 152385926, 164143652, 191599181, 198145581, 217419202, 238329687,
                247482304, 257520185, 283540304, 288689443, 315264704, 322314652, 348890037,
                367865216, 380066193,
            ],
            [
                14361964, 29977809, 32716444, 61209771, 67456205, 84275051, 108494439, 120604547,
                132225184, 150270452, 174805952, 178895254, 193207923, 211610196, 226280582,
                252505246, 261362261, 279862797, 301364059, 312864848, 328367036, 349372619,
                363873742, 372375971,
            ],
        ],
    ),
    (
        2,
        [
            [
                7183769, 20516649, 39152584, 52781975, 77701316, 93601195, 110974967, 120231173,
                133868253, 155592901, 175475422, 177544177, 200566596, 216891327, 233395020,
                254185974, 262895266, 278410832, 292920684, 319379319, 322204422, 336221890,
                367921580, 382473419,
            ],
            [
                6795459, 20749941, 41214806, 48384730, 69228303, 91543400, 97870046, 126509633,
                128288926, 147380229, 168821491, 180664107, 196716747, 209594531, 231464450,
                249238293, 271348184, 278589895, 299519716, 304777228, 324198653, 340881419,
                365134614, 377539496,
            ],
        ],
    ),
    (
        5,
        [
            [
                10626903, 18197008, 37457365, 54244692, 77776137, 91580104, 107599680, 114702802,
                130896092, 144396520, 174381910, 183242171, 203176873, 223433984, 226681080,
                241655211, 271061202, 274073612, 288466682, 313157088, 335503969, 345853396,
                354518746, 371799268,
            ],
            [
                5415908, 29404233, 47620852, 57723341, 71762311, 85538640, 109340164, 125236373,
                140040825, 151548202, 175041854, 186698035, 192908672, 208700979, 239300649,
                242096160, 265176581, 277955460, 292128189, 307146135, 324919784, 340850416,
                366169225, 382843537,
            ],
        ],
    ),
];

fn engram() -> EngramConfig {
    match DeepSeekV41Config::from_json(&released_config()) {
        Ok(DeepSeekV41Config {
            engram: Some(engram),
            ..
        }) => engram,
        other => panic!("no engram config: {other:?}"),
    }
}

/// Every class is its own token.
fn identity() -> TokenClasses {
    TokenClasses {
        class_of_token: (0..VOCABULARY).collect(),
    }
}

fn hash() -> NgramHash {
    match NgramHash::new(&engram(), &identity()) {
        Ok(hash) => hash,
        Err(error) => panic!("{error}"),
    }
}

#[test]
fn primes_offsets_and_multipliers_are_the_released_ones() {
    let hash = hash();
    assert_eq!(hash.primes, PRIMES);
    assert_eq!(hash.multipliers, MULTIPLIERS);
    for (table, rows) in [384_006_168, 384_016_682].into_iter().enumerate() {
        assert_eq!(PRIMES[table].iter().sum::<u64>(), rows);
        assert_eq!(hash.offsets[table][0], 0);
        assert_eq!(hash.offsets[table][23] + PRIMES[table][23], rows);
    }
}

#[test]
fn rows_equal_the_official_hash() {
    let hash = hash();
    for (position, tables) in ROWS {
        for (table, rows) in tables.iter().enumerate() {
            assert_eq!(hash.rows(table, &CLASSES[..=position]), rows);
        }
    }
}

#[test]
fn look_back_before_the_start_reads_the_pad_class() {
    let hash = hash();
    // Pad is class 2 here, so an explicit pad in front changes nothing.
    assert_eq!(hash.rows(0, &[7]), hash.rows(0, &[2, 2, 2, 7]));
    assert_ne!(hash.rows(0, &[7]), hash.rows(0, &[3, 2, 2, 7]));
    // A fourth look-back token is out of reach.
    assert_eq!(hash.rows(0, &[9, 2, 2, 2, 7]), hash.rows(0, &[7]));
    // Only the longest n-grams see the third one.
    let (near, far) = (hash.rows(0, &[2, 2, 2, 7]), hash.rows(0, &[3, 2, 2, 7]));
    assert_eq!(near[..16], far[..16]);
}

#[test]
fn table_sizes_and_classes_are_checked() {
    let mut wrong = engram();
    wrong.num_embeddings[1] += 1;
    let refused = |config: &EngramConfig, classes: &TokenClasses| {
        matches!(
            NgramHash::new(config, classes),
            Err(OracleError::InvalidConfig { .. })
        )
    };
    assert!(refused(&wrong, &identity()));
    let outside = TokenClasses {
        class_of_token: vec![0, 1, VOCABULARY],
    };
    assert!(refused(&engram(), &outside));
}
