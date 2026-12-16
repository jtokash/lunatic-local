#![cfg(feature = "vulkan")]
use std::process::Command;

#[test]
fn missing_flint_draft_is_not_silently_ignored() {
    let output = Command::new(env!("CARGO_BIN_EXE_perf_flint"))
        .args(["--model", "nonexistent.gguf", "--dflash"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--dflash requires"));
}

#[test]
#[ignore = "requires the Flint v1.1 NVFP4 and DFlash2 Q8_0 GGUFs and 22 GiB Vulkan heap"]
fn flint_draft_matches_scalar_across_partial_blocks() {
    let output = Command::new(env!("CARGO_BIN_EXE_perf_flint"))
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
        .args([
            "--dflash", "models/Flint-DFlash2/Flint-DFlash2-Q8_0.gguf",
            "--ctx", "2048", "--iters", "34",
            "--prompt", "Write Python code for a stable merge sort and include examples and unit tests.",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let log = String::from_utf8(output.stdout).unwrap();
    assert!(log.contains("exact=34/34") && !log.contains("accepted=0/"), "{log}");
}
