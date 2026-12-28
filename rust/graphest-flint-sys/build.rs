use graphest_build::{
    bindgen_clang_args, download, execute_or_panic, load_cache, save_cache, target_cpu_cflag,
    to_unix_path, to_unix_paths, user_cache_dir,
};
use std::{env, fs, path::PathBuf, process::Command};

// The main branch as of 2026-12-20.
const FLINT_GIT_COMMIT: &str = "e04444e3147165ce78dacdf667f31c336102a844";
const FLINT_SHA256: &str = "348ebbb3cb09d9a24cdc3660a326f1df1c111562f463c0e90647ee414f2dad66";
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
    cflags: String,
    gmp_dir: PathBuf,
    include_dir: PathBuf,
    lib_dir: PathBuf,
    makeflags: String,
    out_dir: PathBuf,
}

fn main() {
    let mut cflags = FLINT_CFLAGS.to_owned();
    if env::var("CARGO_CFG_WINDOWS").is_ok() {
        // For a 32-bit integer `n`, such as an `mp_size_t` on Windows, GCC 16.2.0 vectorizes
        // `while (p[n - 1] == 0) n--;` incorrectly: the loop may read the page before the one
        // that contains `p[0]`, which crashes if that page is not mapped.
        cflags = format!("{cflags} -fno-tree-loop-vectorize");
    }
    if let Some(flag) = target_cpu_cflag() {
        cflags = format!("{cflags} {flag}");
    }
    let build_key = format!("{}{cflags}", &FLINT_GIT_COMMIT[..12]).replace([' ', '='], "");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join(&build_key);
    let pkg_name = env::var("CARGO_PKG_NAME").unwrap();
    let pkg_version = env::var("CARGO_PKG_VERSION").unwrap();
    let env = Environment {
        build_dir: out_dir.join("build"),
        cache_dir: user_cache_dir().map(|c| c.join(pkg_name).join(pkg_version).join(&build_key)),
        cflags,
        gmp_dir: PathBuf::from(env::var_os("DEP_GMP_OUT_DIR").unwrap()),
        include_dir: out_dir.join("include"),
        lib_dir: out_dir.join("lib"),
        makeflags: "-j".to_owned(),
        out_dir: out_dir.clone(),
    };
    fs::create_dir_all(&env.build_dir)
        .unwrap_or_else(|_| panic!("failed to create the directory: {:?}", env.build_dir));

    load_cache(env.cache_dir.as_deref(), &env.include_dir, &env.lib_dir);
    build_flint(&env);
    save_cache(env.cache_dir.as_deref(), &env.include_dir, &env.lib_dir);
    run_arb_bindgen(&env);
    write_link_info(&env);
}

fn build_flint(env: &Environment) {
    if env.lib_dir.join("libflint.a").exists() {
        return;
    }

    // Start from a fresh copy of the source, as an earlier build may have stopped halfway.
    let build_dir = env.build_dir.join("flint-build");
    let _ = fs::remove_dir_all(&build_dir);
    fs::create_dir_all(&build_dir).unwrap();
    download(
        &format!("https://github.com/flintlib/flint/archive/{FLINT_GIT_COMMIT}.tar.gz"),
        FLINT_SHA256,
        &env.build_dir.join("flint.tar.gz"),
    );
    execute_or_panic(Command::new("tar").current_dir(&env.build_dir).args([
        "xf",
        "flint.tar.gz",
        "--directory",
        "flint-build",
        "--strip-components=1",
    ]));
    let patch_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("patches");
    for patch in FLINT_PATCHES {
        // Not `git apply`, which silently skips every file if the directory is inside
        // another Git repository, such as a checkout containing OUT_DIR.
        execute_or_panic(
            Command::new("patch")
                .current_dir(&build_dir)
                .args(["--strip=1", "--force", "--input"])
                .arg(to_unix_path(&patch_dir.join(patch))),
        );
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
    let clang_args = [
        "-DACB_INLINES_C",
        "-DARB_INLINES_C",
        "-DARF_INLINES_C",
        "-DMAG_INLINES_C",
        "-I",
        &include_dir,
    ];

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
                .join("acb_hypgeom.h")
                .to_str()
                .unwrap(),
        )
        .header(
            env.include_dir
                .join("flint")
                .join("acb_poly.h")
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
        .clang_args(clang_args)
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
