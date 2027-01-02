//! Compiles the picture coder with the system C compiler. Nothing is downloaded: everything needed is in this folder.
use std::{env, path::PathBuf, process::Command};

fn main() {
    for file in ["csrc/coder.c", "src/coder.bin", "src/tables.bin"] { println!("cargo:rerun-if-changed={file}"); }
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let object = out.join("coder.o");
    let picture_flags = ["320", "480", "640"].iter()
        .find(|w| env::var_os(format!("CARGO_FEATURE_WEIGHTED_{w}")).is_some()).map(|w| format!("-DV8_WIDTH={w}"));
    // some compilers do not know "native"
    let done = [&["-march=native"][..], &["-mcpu=native"], &[]].iter().any(|this| {
        Command::new(env::var("CC").unwrap_or_else(|_| "cc".into()))
            .args(["-O3", "-ffast-math", "-fPIC", "-fvisibility=hidden", "-Wall"]).args(*this)
            .args(&picture_flags)
            .args(["-c", "csrc/coder.c", "-o"]).arg(&object).status().expect("no C compiler").success()
    });
    assert!(done, "csrc/coder.c did not compile");
    let library = out.join("libv8coder.a");
    let _ = std::fs::remove_file(&library);
    let ok = Command::new(env::var("AR").unwrap_or_else(|_| "ar".into()))
        .arg("crs").arg(&library).arg(&object).status().expect("no ar").success();
    assert!(ok, "ar failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=v8coder");
    if env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "linux") { println!("cargo:rustc-link-lib=m"); }
}
