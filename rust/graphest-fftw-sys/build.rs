use graphest_build::{
    bindgen_clang_args, download, execute_or_panic, load_cache, save_cache, target_cpu_cflag,
    to_unix_path, user_cache_dir,
};
use std::{env, fs, path::PathBuf, process::Command};

const FFTW_VERSION: &str = "3.3.10";
const FFTW_SHA256: &str = "56c932549852cddcfafdab3820b0200c7742675be92179e59e6215b340e26467";
// Setting CFLAGS replaces FFTW's defaults, from which this drops -mtune=native (tuning for the
// build machine), and -malign-double and -fno-schedule-insns of GCC (its defaults on x86-64).
const FFTW_CFLAGS: &str = "-O3 -fomit-frame-pointer -fstrict-aliasing";

struct Environment {
    build_dir: PathBuf,
    cache_dir: Option<PathBuf>,
    cflags: String,
    configure_options: Vec<&'static str>,
    include_dir: PathBuf,
    lib_dir: PathBuf,
    makeflags: String,
    out_dir: PathBuf,
}

fn main() {
    let cpu_features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap();
    let cpu_features = cpu_features.split(',').collect::<Vec<_>>();
    let mut cflags = FFTW_CFLAGS.to_owned();
    if let Some(flag) = target_cpu_cflag() {
        cflags = format!("{cflags} {flag}");
    }
    let mut configure_options = vec![];
    if env::var("CARGO_CFG_WINDOWS").is_ok() {
        // http://www.fftw.org/install/windows.html
        configure_options.push("--with-our-malloc");
    }
    if cpu_features.contains(&"avx2") {
        configure_options.push("--enable-avx2");
    }
    if cpu_features.contains(&"neon") {
        configure_options.push("--enable-neon");
    }
    let build_key =
        format!("{FFTW_VERSION}{cflags}{}", configure_options.join(" ")).replace([' ', '='], "");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join(&build_key);
    let pkg_name = env::var("CARGO_PKG_NAME").unwrap();
    let pkg_version = env::var("CARGO_PKG_VERSION").unwrap();
    let env = Environment {
        build_dir: out_dir.join("build"),
        cache_dir: user_cache_dir().map(|c| c.join(pkg_name).join(pkg_version).join(&build_key)),
        cflags,
        configure_options,
        include_dir: out_dir.join("include"),
        lib_dir: out_dir.join("lib"),
        makeflags: "-j".to_owned(),
        out_dir: out_dir.clone(),
    };
    fs::create_dir_all(&env.build_dir)
        .unwrap_or_else(|_| panic!("failed to create the directory: {:?}", env.build_dir));

    load_cache(env.cache_dir.as_deref(), &env.include_dir, &env.lib_dir);
    build_fftw(&env);
    save_cache(env.cache_dir.as_deref(), &env.include_dir, &env.lib_dir);
    run_fftw_bindgen(&env);
    write_link_info(&env);
}

fn build_fftw(env: &Environment) {
    if env.lib_dir.join("libfftw3f.a").exists() {
        return;
    }

    // Start from a fresh copy of the source, as an earlier build may have stopped halfway.
    let build_dir = env.build_dir.join("fftw-build");
    let _ = fs::remove_dir_all(&build_dir);
    fs::create_dir_all(&build_dir).unwrap();
    download(
        &format!("https://www.fftw.org/fftw-{FFTW_VERSION}.tar.gz"),
        FFTW_SHA256,
        &env.build_dir.join("fftw.tar.gz"),
    );
    execute_or_panic(Command::new("tar").current_dir(&env.build_dir).args([
        "xf",
        "fftw.tar.gz",
        "--directory",
        "fftw-build",
        "--strip-components=1",
    ]));

    execute_or_panic(
        Command::new("sh")
            .current_dir(&build_dir)
            .arg("-c")
            .arg(
                [
                    &[
                        "./configure",
                        "--disable-doc",
                        "--disable-fortran",
                        "--enable-float",
                        &format!("--prefix={}", to_unix_path(&env.out_dir)),
                    ][..],
                    &env.configure_options[..],
                ]
                .concat()
                .join(" "),
            )
            .env("CFLAGS", &env.cflags),
    );
    execute_or_panic(
        Command::new("make")
            .current_dir(&build_dir)
            .env("MAKEFLAGS", &env.makeflags),
    );
    execute_or_panic(
        Command::new("make")
            .current_dir(&build_dir)
            .arg("check")
            .env("MAKEFLAGS", &env.makeflags),
    );
    execute_or_panic(Command::new("make").current_dir(&build_dir).arg("install"));
}

fn run_fftw_bindgen(env: &Environment) {
    let binding_file = env.out_dir.join("fftw.rs");
    println!(
        "cargo:rustc-env=FFTW_BINDINGS={}",
        binding_file.to_str().unwrap()
    );
    if binding_file.exists() {
        return;
    }

    bindgen::Builder::default()
        .header(env.include_dir.join("fftw3.h").to_str().unwrap())
        .allowlist_function("fftwf_.*")
        .clang_args(bindgen_clang_args())
        .generate()
        .expect("failed to generate bindings")
        .write_to_file(binding_file.clone())
        .unwrap_or_else(|_| {
            panic!(
                "failed to write to the file: {}",
                binding_file.to_string_lossy()
            )
        });
}

fn write_link_info(env: &Environment) {
    println!(
        "cargo:rustc-link-search=native={}",
        env.lib_dir.to_str().unwrap()
    );
    println!("cargo:rustc-link-lib=static=fftw3f");
}
