use super::{CacheDomain, allowed_cpus, parse_cpu_list};

#[test]
fn kernel_cpu_lists_are_read() {
    assert_eq!(parse_cpu_list("3\n"), Some(vec![3]));
    assert_eq!(parse_cpu_list("0-2,12-13\n"), Some(vec![0, 1, 2, 12, 13]));
    for wrong in ["", "a", "1-", "0-99999", "1,,2"] {
        assert_eq!(parse_cpu_list(wrong), None, "{wrong:?}");
    }
}

#[test]
fn a_kept_thread_may_use_only_allowed_cpus() {
    let checked = std::thread::spawn(|| {
        let before = allowed_cpus().expect("affinity");
        // None on a machine with one last-level cache.
        let Some(domain) = CacheDomain::of_this_thread() else {
            return;
        };
        domain.keep_this_thread();
        let after = allowed_cpus().expect("affinity");
        // SAFETY: both sets are initialised.
        let (all, kept) = unsafe { (libc::CPU_COUNT(&before), libc::CPU_COUNT(&after)) };
        assert!(kept > 0 && kept < all, "{kept} of {all}");
        for cpu in 0..libc::CPU_SETSIZE as usize {
            // SAFETY: `cpu` is below CPU_SETSIZE.
            let (was, is) =
                unsafe { (libc::CPU_ISSET(cpu, &before), libc::CPU_ISSET(cpu, &after)) };
            assert!(was || !is, "cpu {cpu} was not allowed");
        }
        // Everything it may use is one domain now.
        assert!(CacheDomain::of_this_thread().is_none());
    });
    assert!(checked.join().is_ok());
}
