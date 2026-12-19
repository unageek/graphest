use std::{
    env, fs, io,
    path::{Path, PathBuf},
    process::{Command, Output},
};

// https://gitlab.com/tspiteri/gmp-mpfr-sys/-/blob/master/build.rs

// The main branch as of 2026-12-13.
const FLINT_GIT_COMMIT: &str = "4e4d9e909742f577d0f9ebff5b9e0ff36459cf76";
const FLINT_GIT_URL: &str = "https://github.com/flintlib/flint.git";
// Patches in the `patches` directory, applied to FLINT in this order.
const FLINT_PATCHES: &[&str] = &[
    // `acb_elliptic_pi` loses accuracy for n > 1 near 1 - m = (1 - n)², and fails on it.
    "elliptic_pi_n_gt_1.patch",
    // `arb_hypgeom_gamma_taylor` bounds |ψ| only at the midpoint of a narrow ball.
    "gamma_taylor_propagated_error.patch",
];
// Setting CFLAGS replaces FLINT's default flags, including -O3 and -std=c11.
// GCC 15 and later default to C23, in which GCC 15.2.0 miscompiles FLINT (flintlib/flint#2340).
const FLINT_CFLAGS: &str = "-O3 -std=c11 -Wno-error";

struct Environment {
    build_dir: PathBuf,
    cache_dir: Option<PathBuf>,
    gmp_dir: PathBuf,
    include_dir: PathBuf,
    lib_dir: PathBuf,
    makeflags: String,
    out_dir: PathBuf,
}

fn main() {
    let build_key = format!(
        "{}{}",
        &FLINT_GIT_COMMIT[..12],
        FLINT_CFLAGS.replace([' ', '='], "")
    );
    // Cargo reuses OUT_DIR when this script changes, so keep the outputs of each build apart.
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join(&build_key);
    let pkg_name = env::var("CARGO_PKG_NAME").unwrap();
    let pkg_version = env::var("CARGO_PKG_VERSION").unwrap();
    let env = Environment {
        build_dir: out_dir.join("build"),
        cache_dir: user_cache_dir().map(|c| c.join(pkg_name).join(pkg_version).join(&build_key)),
        gmp_dir: PathBuf::from(env::var_os("DEP_GMP_OUT_DIR").unwrap()),
        include_dir: out_dir.join("include"),
        lib_dir: out_dir.join("lib"),
        makeflags: "-j".to_owned(),
        out_dir: out_dir.clone(),
    };
    fs::create_dir_all(&env.build_dir)
        .unwrap_or_else(|_| panic!("failed to create the directory: {:?}", env.build_dir));

    load_cache(&env);
    build_flint(&env);
    save_cache(&env);
    run_arb_bindgen(&env);
    write_link_info(&env);
}

fn load_cache(env: &Environment) {
    if let Some(c) = &env.cache_dir {
        let _ = copy_dir_all(c.join("include"), env.include_dir.clone());
        let _ = copy_dir_all(c.join("lib"), env.lib_dir.clone());
    }
}

fn build_flint(env: &Environment) {
    if env.lib_dir.join("libflint.a").exists() {
        return;
    }

    let build_dir = env.build_dir.join("flint-build");
    if !build_dir.exists() {
        // `git clone` cannot check out an arbitrary commit, so fetch it into a new repository,
        // which is moved into place only if that succeeds.
        let fetch_dir = env.build_dir.join("flint-fetch");
        let _ = fs::remove_dir_all(&fetch_dir);
        fs::create_dir_all(&fetch_dir).unwrap();
        for args in [
            &["init", "--quiet"][..],
            &["fetch", "--depth", "1", FLINT_GIT_URL, FLINT_GIT_COMMIT],
            &["checkout", "--quiet", "FETCH_HEAD"],
        ] {
            execute_or_panic(Command::new("git").current_dir(&fetch_dir).args(args));
        }
        let patch_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("patches");
        for patch in FLINT_PATCHES {
            execute_or_panic(
                Command::new("git")
                    .current_dir(&fetch_dir)
                    .arg("apply")
                    .arg(to_unix_path(&patch_dir.join(patch))),
            );
        }
        fs::rename(&fetch_dir, &build_dir).unwrap();
    }

    execute_or_panic(
        Command::new("sh")
            .current_dir(&build_dir)
            .arg("-c")
            .arg("./bootstrap.sh")
            // MSYS2 passes the variable to native programs, such as Node.js, as Windows paths,
            // which aclocal cannot read.
            .envs(env::var("ACLOCAL_PATH").map(|paths| ("ACLOCAL_PATH", to_unix_paths(&paths)))),
    );
    execute_or_panic(
        Command::new("sh")
            .current_dir(&build_dir)
            .arg("-c")
            .arg(
                [
                    "./configure",
                    "--disable-shared",
                    "--enable-static",
                    &format!("--prefix={}", to_unix_path(&env.out_dir)),
                    &format!("--with-gmp={}", to_unix_path(&env.gmp_dir)),
                    &format!("--with-mpfr={}", to_unix_path(&env.gmp_dir)),
                    "ABI=64",
                ]
                .join(" "),
            )
            .env("CFLAGS", FLINT_CFLAGS),
    );
    execute_or_panic(
        Command::new("make")
            .current_dir(&build_dir)
            .env("MAKEFLAGS", &env.makeflags),
    );
    execute_or_panic(
        Command::new("make")
            .current_dir(&build_dir)
            .arg("tests")
            .env("MAKEFLAGS", &env.makeflags),
    );
    execute_or_panic(
        Command::new("make")
            .current_dir(&build_dir)
            .arg("check")
            .env("FLINT_TEST_MULTIPLIER", "0.1")
            .env("MAKEFLAGS", &env.makeflags),
    );
    execute_or_panic(Command::new("make").current_dir(&build_dir).arg("install"));
}

fn run_arb_bindgen(env: &Environment) {
    let binding_file = env.out_dir.join("arb.rs");
    println!(
        "cargo:rustc-env=ARB_BINDINGS={}",
        binding_file.to_str().unwrap()
    );
    if binding_file.exists() {
        return;
    }

    let include_dir = env.gmp_dir.join("include").to_str().unwrap().to_owned();
    let mut clang_args = vec![
        "-DACB_INLINES_C",
        "-DARB_INLINES_C",
        "-DARF_INLINES_C",
        "-DMAG_INLINES_C",
        "-I",
        &include_dir,
    ];

    // https://github.com/rust-lang/rust-bindgen/issues/1760
    if cfg!(all(
        target_arch = "x86_64",
        target_os = "windows",
        target_env = "gnu"
    )) {
        clang_args.push("--target=x86_64-pc-windows-gnu");
    }

    bindgen::Builder::default()
        .header(
            env.include_dir
                .join("flint")
                .join("acb.h")
                .to_str()
                .unwrap(),
        )
        .header(
            env.include_dir
                .join("flint")
                .join("acb_dirichlet.h")
                .to_str()
                .unwrap(),
        )
        .header(
            env.include_dir
                .join("flint")
                .join("acb_elliptic.h")
                .to_str()
                .unwrap(),
        )
        .header(
            env.include_dir
                .join("flint")
                .join("arb.h")
                .to_str()
                .unwrap(),
        )
        .header(
            env.include_dir
                .join("flint")
                .join("arb_hypgeom.h")
                .to_str()
                .unwrap(),
        )
        .header(
            env.include_dir
                .join("flint")
                .join("arf.h")
                .to_str()
                .unwrap(),
        )
        .header(
            env.include_dir
                .join("flint")
                .join("mag.h")
                .to_str()
                .unwrap(),
        )
        .allowlist_function("(acb|arb|arf|mag)_.*")
        .clang_args(&clang_args)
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

fn save_cache(env: &Environment) {
    if let Some(c) = &env.cache_dir {
        let _ = copy_dir_all(env.include_dir.clone(), c.join("include"));
        let _ = copy_dir_all(env.lib_dir.clone(), c.join("lib"));
    }
}

fn write_link_info(env: &Environment) {
    println!(
        "cargo:rustc-link-search=native={}",
        env.gmp_dir.join("lib").to_str().unwrap()
    );
    println!("cargo:rustc-link-lib=static=gmp");
    println!("cargo:rustc-link-lib=static=mpfr");
    println!(
        "cargo:rustc-link-search=native={}",
        env.lib_dir.to_str().unwrap()
    );
    println!("cargo:rustc-link-lib=static=flint");
}

/// Copies all files and directories in `from` into `to`, preserving the directory structure.
///
/// The directory `to` is created if it does not exist. Symlinks are ignored.
fn copy_dir_all<P: AsRef<Path>, Q: AsRef<Path>>(from: P, to: Q) -> io::Result<()> {
    fs::create_dir_all(&to)?;

    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let from = entry.path();
        let to = to.as_ref().join(entry.file_name());
        let ty = entry.file_type()?;
        if ty.is_dir() {
            copy_dir_all(from, to)?;
        } else if ty.is_file() {
            fs::copy(from, to)?;
        }
    }

    Ok(())
}

fn execute_or_panic(cmd: &mut Command) -> Output {
    let output = cmd
        .output()
        .unwrap_or_else(|_| panic!("failed to execute the command: {:?}", cmd));

    if !output.status.success() {
        if let Some(code) = output.status.code() {
            panic!(
                "the process exited with code {}: {:?}\nstdout:\n{}\nstderr:\n{}",
                code,
                cmd,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        } else {
            panic!("the process is terminated by a signal: {:?}", cmd);
        }
    }

    output
}

fn to_unix_path(path: &Path) -> String {
    let s = path.to_str().unwrap();
    if cfg!(windows) {
        let output = execute_or_panic(Command::new("cygpath").arg(s));
        String::from_utf8_lossy(&output.stdout).trim().to_owned()
    } else {
        s.to_owned()
    }
}

fn to_unix_paths(paths: &str) -> String {
    if cfg!(windows) {
        let output = execute_or_panic(Command::new("cygpath").arg("-p").arg(paths));
        String::from_utf8_lossy(&output.stdout).trim().to_owned()
    } else {
        paths.to_owned()
    }
}

fn user_cache_dir() -> Option<PathBuf> {
    let host = env::var("HOST").ok()?;

    if host.contains("darwin") {
        env::var_os("HOME")
            .filter(|s| !s.is_empty())
            .map(|s| PathBuf::from(s).join("Library").join("Caches"))
    } else if host.contains("linux") {
        env::var_os("XDG_CACHE_HOME")
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                env::var_os("HOME")
                    .filter(|s| !s.is_empty())
                    .map(|s| PathBuf::from(s).join(".cache"))
            })
    } else if host.contains("windows") {
        env::var_os("LOCALAPPDATA")
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    } else {
        None
    }
}
