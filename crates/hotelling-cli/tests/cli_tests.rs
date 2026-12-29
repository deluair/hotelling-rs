//! End-to-end integration tests for the `hotelling` zero-dependency CLI binary.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_hotelling")
}

fn fixture_csv() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../hotelling-core/tests/fixtures/wb_pinksheet_exhaustible_slice.csv")
}

fn temp_out_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("hotelling_cli_test_{}_{name}", std::process::id()))
}

#[test]
fn cli_help_and_version_succeed() {
    let help = Command::new(bin_path()).arg("--help").output().unwrap();
    assert!(help.status.success());
    let stdout = String::from_utf8_lossy(&help.stdout);
    assert!(stdout.contains("PRODUCTION SUBCOMMANDS"));
    assert!(stdout.contains("estimate"));
    assert!(stdout.contains("parity"));
    assert!(stdout.contains("bench"));
    assert!(stdout.contains("demo"));

    let ver = Command::new(bin_path()).arg("--version").output().unwrap();
    assert!(ver.status.success());
    let v_out = String::from_utf8_lossy(&ver.stdout);
    assert!(v_out.starts_with("hotelling "));
}

#[test]
fn cli_demo_text_and_json_succeed() {
    let text_out = Command::new(bin_path()).arg("demo").output().unwrap();
    assert!(
        text_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&text_out.stderr)
    );
    let txt = String::from_utf8_lossy(&text_out.stdout);
    assert!(txt.contains("Hotelling (1931)"));
    assert!(txt.contains("Pindyck (1978)"));
    assert!(txt.contains("Dixit-Pindyck"));
    assert!(txt.contains("Salant (1976)"));

    let json_out = Command::new(bin_path())
        .args(["demo", "--json", "--threads", "2"])
        .output()
        .unwrap();
    assert!(json_out.status.success());
    let j = String::from_utf8_lossy(&json_out.stdout);
    assert!(j.contains("\"subcommand\": \"demo\""));
    assert!(j.contains("\"dixit_pindyck_entry_trigger\""));
    assert!(j.contains("\"salant_t_cartel\""));
}

#[test]
fn cli_estimate_on_fixture_csv_writes_valid_json() {
    let out_file = temp_out_path("estimate.json");
    let _ = fs::remove_file(&out_file);

    let out = Command::new(bin_path())
        .args([
            "estimate",
            "--input",
            fixture_csv().to_str().unwrap(),
            "--commodity",
            "Tin",
            "--paths",
            "1000",
            "--bootstrap",
            "50",
            "--permutations",
            "100",
            "--threads",
            "2",
            "--output",
            out_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"subcommand\": \"estimate\""));
    assert!(stdout.contains("\"commodity\": \"Tin\""));
    assert!(stdout.contains("\"n_observations\": 799"));
    assert!(stdout.contains("\"schwartz_smith\""));

    let written = fs::read_to_string(&out_file).unwrap();
    assert!(written.contains("\"dp_entry_trigger\""));
    let _ = fs::remove_file(&out_file);
}

#[test]
fn cli_parity_on_fixture_csv_succeeds() {
    let out_file = temp_out_path("parity.json");
    let _ = fs::remove_file(&out_file);

    let out = Command::new(bin_path())
        .args([
            "parity",
            "--input",
            fixture_csv().to_str().unwrap(),
            "--commodity",
            "Urea",
            "--paths",
            "1000",
            "--threads",
            "2",
            "--output",
            out_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"subcommand\": \"parity\""));
    assert!(stdout.contains("\"hotelling\""));
    assert!(stdout.contains("\"pindyck\""));
    assert!(stdout.contains("\"real_options\""));
    assert!(stdout.contains("\"pde\""));
    assert!(stdout.contains("\"lsmc\""));
    assert!(stdout.contains("\"salant\""));
    assert!(stdout.contains("\"empirical\""));
    assert!(out_file.exists());
    let _ = fs::remove_file(&out_file);
}

#[test]
fn cli_bench_runs_and_reports_timings() {
    let out_file = temp_out_path("bench.json");
    let _ = fs::remove_file(&out_file);

    let out = Command::new(bin_path())
        .args([
            "bench",
            "--input",
            fixture_csv().to_str().unwrap(),
            "--commodity",
            "Zinc",
            "--runs",
            "1",
            "--paths",
            "1000",
            "--threads",
            "2",
            "--output",
            out_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"subcommand\": \"bench\""));
    assert!(stdout.contains("\"cold_elapsed_ms\""));
    assert!(stdout.contains("\"median_warm_ms\""));
    assert!(stdout.contains("\"scale_ms_median\""));
    assert!(stdout.contains("\"threads_scaling\""));
    assert!(stdout.contains("\"empirical_obs\": 799"));
    assert!(out_file.exists());
    let _ = fs::remove_file(&out_file);
}

#[test]
fn cli_invalid_arguments_return_nonzero_exit_code() {
    let bad_sub = Command::new(bin_path())
        .arg("nonexistent-subcommand")
        .output()
        .unwrap();
    assert!(!bad_sub.status.success());
    assert!(String::from_utf8_lossy(&bad_sub.stderr).contains("error:"));

    let bad_pos = Command::new(bin_path())
        .args(["demo", "unexpected_positional"])
        .output()
        .unwrap();
    assert!(!bad_pos.status.success());

    let bad_num = Command::new(bin_path())
        .args(["real-options", "--sigma", "not_a_float"])
        .output()
        .unwrap();
    assert!(!bad_num.status.success());

    let bad_domain = Command::new(bin_path())
        .args(["real-options", "--sigma", "-0.25"])
        .output()
        .unwrap();
    assert!(!bad_domain.status.success());

    let missing_file = Command::new(bin_path())
        .args([
            "estimate",
            "--input",
            "/tmp/definitely_missing_hotelling.csv",
        ])
        .output()
        .unwrap();
    assert!(!missing_file.status.success());
}
