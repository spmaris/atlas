use crate::{
    bench::sensors::Sensors,
    bench::transient::{StepFingerprint, TransientCheck, compare, describe, validate},
    error::CliError,
};

fn step(token: u64, logit_bits: u32, digest: u64) -> StepFingerprint {
    StepFingerprint {
        selected_token: token,
        selected_logit_bits: logit_bits,
        logits_digest: Some(digest),
    }
}

fn run() -> Vec<StepFingerprint> {
    vec![step(1, 10, 100), step(2, 20, 200), step(3, 30, 300)]
}

#[test]
fn equal_runs_do_not_deviate() {
    assert_eq!(compare(&run(), &run()), None);
    assert_eq!(compare(&[], &[]), None);
}

#[test]
fn a_differing_logit_alone_is_named_with_its_step() {
    let mut got = run();
    got[1].selected_logit_bits = 21;
    got[2].selected_logit_bits = 31;
    let deviation = compare(&run(), &got);
    let Some(deviation) = deviation else {
        panic!("the runs differ");
    };
    assert_eq!(deviation.first_step, 1);
    assert_eq!(deviation.differing_steps, 2);
    assert_eq!(deviation.fields, ["selected_logit"]);
    assert_eq!(deviation.want, Some(run()[1]));
    assert_eq!(deviation.got, Some(got[1]));
}

#[test]
fn a_differing_token_and_digest_are_both_named() {
    let mut got = run();
    got[0].selected_token = 9;
    got[0].logits_digest = Some(101);
    let Some(deviation) = compare(&run(), &got) else {
        panic!("the runs differ");
    };
    assert_eq!(deviation.first_step, 0);
    assert_eq!(deviation.differing_steps, 1);
    assert_eq!(deviation.fields, ["selected_token", "logits_digest"]);
}

#[test]
fn different_lengths_deviate_at_the_end_of_the_shorter() {
    let mut longer = run();
    longer.push(step(4, 40, 400));
    let Some(deviation) = compare(&run(), &longer) else {
        panic!("the lengths differ");
    };
    assert_eq!(deviation.first_step, 3);
    assert_eq!(deviation.differing_steps, 0);
    assert_eq!((deviation.want_len, deviation.got_len), (3, 4));
    assert!(deviation.fields.is_empty());
    assert_eq!((deviation.want, deviation.got), (None, Some(longer[3])));
    assert!(compare(&longer, &run()).is_some());
}

#[test]
fn the_first_repeat_is_the_reference_and_later_ones_are_counted() {
    let mut check = TransientCheck::new(0);
    assert_eq!(check.observe("plain", 0, run()), None);
    assert_eq!(check.observe("plain", 0, run()), None);
    let mut got = run();
    got[2].selected_logit_bits = 31;
    assert!(check.observe("plain", 0, got.clone()).is_some());
    // Another prompt and another route have their own reference.
    assert_eq!(check.observe("plain", 1, got.clone()), None);
    assert_eq!(check.observe("draft", 0, got), None);
    assert_eq!(
        check.summary_line(),
        "TRANSIENT_SUMMARY generations_checked=2 generations_differing=1"
    );
}

#[test]
fn the_deviation_line_names_route_step_fields_values_and_sensors() {
    let mut got = run();
    got[1].selected_logit_bits = 21;
    let Some(deviation) = compare(&run(), &got) else {
        panic!("the runs differ");
    };
    let sensors = Sensors {
        junction_celsius: Some(99),
        power_watts: Some(341),
        ..Sensors::default()
    };
    let line = describe(("plain", 3, 9), &deviation, &sensors);
    assert_eq!(
        line,
        "TRANSIENT route=plain prompt=3 repeat=9 first_step=1 differing_steps=1 of 3 len_want=3 len_got=3 fields=[selected_logit] want=(token=2 logit_bits=0x00000014 digest=00000000000000c8) got=(token=2 logit_bits=0x00000015 digest=00000000000000c8) tj=99C mem=absent edge=absent power=341W fan=absent cap=absent"
    );
}

#[test]
fn the_flag_needs_digests_and_one_stream() {
    assert!(validate(false, true, 4, true).is_ok());
    assert!(validate(true, false, 1, false).is_ok());
    assert!(matches!(
        validate(true, true, 1, false),
        Err(CliError::TransientCheckNeedsDigests)
    ));
    assert!(matches!(
        validate(true, false, 2, false),
        Err(CliError::TransientCheckUnavailable(_))
    ));
    assert!(matches!(
        validate(true, false, 1, true),
        Err(CliError::TransientCheckUnavailable(_))
    ));
}
