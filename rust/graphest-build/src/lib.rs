use sha2::{Digest, Sha256};
use std::{
    env, fs, io,
    path::{Path, PathBuf},
    process::{self, Command, Output},
};

/// Returns the clang arguments that bindgen needs for the target.
///
/// bindgen passes `--target` only when cross-compiling, but libclang may default to the MSVC
/// target where the target is windows-gnu (rust-lang/rust-bindgen#1760).
pub fn bindgen_clang_args() -> Vec<String> {
    if env::var("CARGO_CFG_TARGET_OS").unwrap() == "windows"
        && env::var("CARGO_CFG_TARGET_ENV").unwrap() == "gnu"
    {
        vec![format!("--target={}", env::var("TARGET").unwrap())]
    } else {
        vec![]
    }
}

/// Downloads `url` to `path`; panics if the SHA-256 digest of the file is not `sha256`.
pub fn download(url: &str, sha256: &str, path: &Path) {
    execute_or_panic(
        Command::new("curl")
            .current_dir(path.parent().unwrap())
            .args([
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--output",
            ])
            .arg(path.file_name().unwrap())
            .arg(url),
    );
    let data =
        fs::read(path).unwrap_or_else(|_| panic!("failed to read the file: {}", path.display()));
    let digest = Sha256::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    if digest != sha256 {
        let _ = fs::remove_file(path);
        panic!("the SHA-256 digest of {url} is {digest}, not {sha256}");
    }
}

/// Runs the command and returns its output; panics with the output if the command fails.
pub fn execute_or_panic(cmd: &mut Command) -> Output {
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

/// Copies the `include` and `lib` directories in `cache_dir` into `include_dir` and `lib_dir`.
pub fn load_cache(cache_dir: Option<&Path>, include_dir: &Path, lib_dir: &Path) {
    if let Some(c) = cache_dir {
        // Do not copy `lib` if copying `include` fails. Otherwise, only `lib` would be copied
        // if another build created `cache_dir` between the two copies.
        let _ = copy_dir_all(c.join("include"), include_dir)
            .and_then(|_| copy_dir_all(c.join("lib"), lib_dir));
    }
}

/// Copies `include_dir` and `lib_dir` into the `include` and `lib` directories in `cache_dir`,
/// unless `cache_dir` already exists.
///
/// The files are copied into a temporary directory, which is then renamed to `cache_dir`,
/// so that another build running at the same time never loads incomplete files.
pub fn save_cache(cache_dir: Option<&Path>, include_dir: &Path, lib_dir: &Path) {
    if let Some(c) = cache_dir {
        if c.exists() {
            return;
        }
        let mut temp_dir = c.as_os_str().to_owned();
        temp_dir.push(format!(".{}", process::id()));
        let temp_dir = PathBuf::from(temp_dir);
        let result = copy_dir_all(include_dir, temp_dir.join("include"))
            .and_then(|_| copy_dir_all(lib_dir, temp_dir.join("lib")))
            .and_then(|_| fs::rename(&temp_dir, c));
        if result.is_err() {
            let _ = fs::remove_dir_all(&temp_dir);
        }
    }
}

/// Returns the compiler flag that selects the CPU that rustc compiles for (`-C target-cpu`).
pub fn target_cpu_cflag() -> Option<String> {
    let rustflags = env::var("CARGO_ENCODED_RUSTFLAGS").ok()?;
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    target_cpu_cflag_from(&rustflags, &target_arch)
}

pub fn to_unix_path(path: &Path) -> String {
    let s = path.to_str().unwrap();
    if cfg!(windows) {
        let output = execute_or_panic(Command::new("cygpath").arg(s));
        String::from_utf8_lossy(&output.stdout).trim().to_owned()
    } else {
        s.to_owned()
    }
}

pub fn to_unix_paths(paths: &str) -> String {
    if cfg!(windows) {
        let output = execute_or_panic(Command::new("cygpath").arg("-p").arg(paths));
        String::from_utf8_lossy(&output.stdout).trim().to_owned()
    } else {
        paths.to_owned()
    }
}

pub fn user_cache_dir() -> Option<PathBuf> {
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

fn target_cpu_cflag_from(encoded_rustflags: &str, target_arch: &str) -> Option<String> {
    let mut flags = encoded_rustflags.split('\x1f');
    let mut cpu = None;
    while let Some(flag) = flags.next() {
        let codegen_option = match flag {
            "-C" | "--codegen" => flags.next(),
            _ => flag
                .strip_prefix("-C")
                .or_else(|| flag.strip_prefix("--codegen=")),
        };
        if let Some(c) = codegen_option.and_then(|o| o.strip_prefix("target-cpu=")) {
            cpu = Some(c);
        }
    }
    let option = match target_arch {
        "x86" | "x86_64" => "-march",
        _ => "-mcpu",
    };
    Some(format!("{option}={}", cpu?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_cache() {
        let dir = env::temp_dir().join(format!("graphest-build-{}", process::id()));
        let include_dir = dir.join("include");
        let lib_dir = dir.join("lib");
        let cache_dir = dir.join("cache").join("1.0-key");
        fs::create_dir_all(&include_dir).unwrap();
        let save = || super::save_cache(Some(&cache_dir), &include_dir, &lib_dir);

        // `lib_dir` does not exist.
        save();
        assert_eq!(fs::read_dir(dir.join("cache")).unwrap().count(), 0);

        fs::create_dir_all(&lib_dir).unwrap();
        fs::write(lib_dir.join("a"), "1").unwrap();
        save();
        fs::write(lib_dir.join("a"), "").unwrap();
        save();
        assert_eq!(fs::read(cache_dir.join("lib").join("a")).unwrap(), b"1");
        assert_eq!(fs::read_dir(dir.join("cache")).unwrap().count(), 1);

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn target_cpu_cflag() {
        let f =
            |flags: &[&str], target_arch| target_cpu_cflag_from(&flags.join("\x1f"), target_arch);

        assert_eq!(
            f(&["-Ctarget-cpu=haswell"], "x86_64").as_deref(),
            Some("-march=haswell")
        );
        assert_eq!(
            f(&["-C", "target-cpu=haswell"], "x86_64").as_deref(),
            Some("-march=haswell")
        );
        assert_eq!(
            f(&["--codegen", "target-cpu=apple-m1"], "aarch64").as_deref(),
            Some("-mcpu=apple-m1")
        );
        assert_eq!(
            f(&["--codegen=target-cpu=apple-m1"], "aarch64").as_deref(),
            Some("-mcpu=apple-m1")
        );
        assert_eq!(
            f(
                &[
                    "-Ctarget-cpu=native",
                    "-Copt-level=3",
                    "-Ctarget-cpu=skylake"
                ],
                "x86_64"
            )
            .as_deref(),
            Some("-march=skylake")
        );
        assert_eq!(f(&["-Clink-arg=-Ctarget-cpu=foo"], "x86_64"), None);
        assert_eq!(f(&[""], "x86_64"), None);
    }
}
