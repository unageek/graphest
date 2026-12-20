#![cfg(all(not(debug_assertions), feature = "arb"))]

use image::{ImageReader, RgbaImage};
use std::{
    fs::create_dir,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
use uuid::Uuid;

const REF_TIMEOUT_MS: u64 = 10000;
const TIMEOUTS_MS: [u64; 5] = [1000, 2000, 4000, 8000, 16000];

fn graph_command(args: &[String], output: &Path, timeout_ms: u64) -> Command {
    let mut cmd = Command::new("../target/release/graph");
    cmd.args(args)
        .arg("--output")
        .arg(output)
        .args(["--timeout", &timeout_ms.to_string()])
        .stdout(Stdio::null());
    cmd
}

fn is_valid_id(id: &str) -> bool {
    &id[0..2] == "t_"
        && Uuid::parse_str(&id[2..]).is_ok_and(|u| {
            u.get_variant() == uuid::Variant::RFC4122
                && u.get_version() == Some(uuid::Version::Random)
        })
}

fn read_image(path: &Path) -> RgbaImage {
    ImageReader::open(path)
        .unwrap()
        .decode()
        .unwrap()
        .to_rgba8()
}

pub fn test(id: &str, args: &[String]) {
    assert!(is_valid_id(id));

    let ref_dir = PathBuf::from("./tests/graph_tests/reference");
    let actual_dir = PathBuf::from("./tests/graph_tests/actual");
    let ref_img_path = ref_dir.join([id, ".png"].concat());
    let actual_img_path = actual_dir.join([id, ".png"].concat());

    if ref_img_path.exists() {
        let _ = create_dir(actual_dir);
        let ref_img = read_image(&ref_img_path);
        let matched = TIMEOUTS_MS.iter().any(|&timeout_ms| {
            let mut cmd = graph_command(args, &actual_img_path, timeout_ms);
            let output = cmd
                .output()
                .unwrap_or_else(|_| panic!("failed to execute the command: {:?}", cmd));
            // The test harness shows this only if the test fails.
            eprint!("{}", String::from_utf8_lossy(&output.stderr));
            assert!(output.status.success());
            read_image(&actual_img_path) == ref_img
        });
        assert!(
            matched,
            "the image does not match the reference even with the timeout of {} ms",
            TIMEOUTS_MS.last().unwrap()
        );
    } else {
        let mut cmd = graph_command(args, &ref_img_path, REF_TIMEOUT_MS);
        let status = cmd
            .status()
            .unwrap_or_else(|_| panic!("failed to execute the command: {:?}", cmd));
        assert!(status.success());
    }
}

#[macro_export]
macro_rules! t {
    ($id:ident, $($arg:expr),+, @bounds($xmin:expr, $xmax:expr, $ymin:expr, $ymax:expr) $(, @$opt:ident($($opt_arg:expr),+))* $(,)?) => {
        t!($id, $($arg),+, "--bounds", stringify!($xmin), stringify!($xmax), stringify!($ymin), stringify!($ymax) $(, @$opt($($opt_arg),+))*);
    };

    ($id:ident, $($arg:expr),+, @dilate($dilate:expr) $(, @$opt:ident($($opt_arg:expr),+))* $(,)?) => {
        t!($id, $($arg),+, "--dilate", $dilate $(, @$opt($($opt_arg),+))*);
    };

    ($id:ident, $($arg:expr),+, @pad_bottom($length:expr) $(, @$opt:ident($($opt_arg:expr),+))* $(,)?) => {
        t!($id, $($arg),+, "--pad-bottom", stringify!($length) $(, @$opt($($opt_arg),+))*);
    };

    ($id:ident, $($arg:expr),+, @pad_left($length:expr) $(, @$opt:ident($($opt_arg:expr),+))* $(,)?) => {
        t!($id, $($arg),+, "--pad-left", stringify!($length) $(, @$opt($($opt_arg),+))*);
    };

    ($id:ident, $($arg:expr),+, @pad_right($length:expr) $(, @$opt:ident($($opt_arg:expr),+))* $(,)?) => {
        t!($id, $($arg),+, "--pad-right", stringify!($length) $(, @$opt($($opt_arg),+))*);
    };

    ($id:ident, $($arg:expr),+, @pad_top($length:expr) $(, @$opt:ident($($opt_arg:expr),+))* $(,)?) => {
        t!($id, $($arg),+, "--pad-top", stringify!($length) $(, @$opt($($opt_arg),+))*);
    };

    ($id:ident, $($arg:expr),+, @pen_size($pen_size:expr) $(, @$opt:ident($($opt_arg:expr),+))* $(,)?) => {
        t!($id, $($arg),+, "--pen-size", stringify!($pen_size) $(, @$opt($($opt_arg),+))*);
    };

    ($id:ident, $($arg:expr),+, @size($width:expr, $height:expr) $(, @$opt:ident($($opt_arg:expr),+))* $(,)?) => {
        t!($id, $($arg),+, "--size", stringify!($width), stringify!($height) $(, @$opt($($opt_arg),+))*);
    };

    ($id:ident, $($arg:expr),+, @ssaa($ssaa:expr) $(, @$opt:ident($($opt_arg:expr),+))* $(,)?) => {
        t!($id, $($arg),+, "--ssaa", stringify!($ssaa) $(, @$opt($($opt_arg),+))*);
    };

    ($id:ident, $($arg:expr),+ $(,)?) => {
        #[test]
        fn $id() {
            let id = stringify!($id);
            let args = vec![$($arg.into()),+];
            $crate::test(id, &args);
        }
    };
}

mod graph_tests {
    mod constant;
    mod dilate;
    mod examples;
    mod explicit;
    mod functions;
    mod implicit;
    mod pad;
    mod parametric;
    mod pen_size;
    mod polar;
    mod ssaa;
}
