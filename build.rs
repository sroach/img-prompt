use std::{env, path::PathBuf, process::Command};

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let developer_dir = env::var_os("DEVELOPER_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            let output = Command::new("xcode-select").arg("-p").output().ok()?;
            output
                .status
                .success()
                .then(|| PathBuf::from(String::from_utf8_lossy(&output.stdout).trim()))
        })
        .expect("Xcode is required to locate the Swift runtime");
    let swift_runtime =
        developer_dir.join("Toolchains/XcodeDefault.xctoolchain/usr/lib/swift/macosx");

    println!(
        "cargo:rustc-link-arg=-Wl,-rpath,{}",
        swift_runtime.display()
    );
    println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");
}
