//! Compiles the small AV1 file with the system C compiler and links libaom.
//! No crates are downloaded: everything needed is this folder and libaom.
use std::{env, path::PathBuf, process::Command};

fn pkg_config(what: &str) -> Vec<String> {
    let out = Command::new("pkg-config").args([what, "aom"]).output();
    match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).split_whitespace().map(String::from).collect(),
        _ => panic!("libaom was not found. Install libaom-dev (Debian, Raspberry Pi OS), libaom-devel (Fedora) or aom (Homebrew, Arch), and pkg-config."),
    }
}

fn main() {
    println!("cargo:rerun-if-changed=csrc/av1.c");
    println!("cargo:rerun-if-changed=src/tables.bin");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let object = out.join("av1.o");
    let ok = Command::new(env::var("CC").unwrap_or_else(|_| "cc".into()))
        .args(["-O2", "-fPIC", "-Wall", "-c", "csrc/av1.c", "-o"]).arg(&object)
        .args(pkg_config("--cflags")).status().expect("no C compiler").success();
    assert!(ok, "csrc/av1.c did not compile");
    let library = out.join("libv8av1.a");
    let _ = std::fs::remove_file(&library);
    let ok = Command::new(env::var("AR").unwrap_or_else(|_| "ar".into()))
        .arg("crs").arg(&library).arg(&object).status().expect("no ar").success();
    assert!(ok, "ar failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=v8av1");
    for word in pkg_config("--libs") {
        if let Some(path) = word.strip_prefix("-L") { println!("cargo:rustc-link-search=native={path}"); }
        if let Some(name) = word.strip_prefix("-l") { println!("cargo:rustc-link-lib={name}"); }
    }
}
