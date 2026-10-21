use std::env;
use std::path::PathBuf;
use std::process::Command;

fn driver_path(script: &str) -> Result<PathBuf, String> {
    if let Some(dir) = env::var_os("T64_QUALITY_DIR") {
        let path = PathBuf::from(dir).join("rust").join(script);
        if path.is_file() {
            return Ok(path);
        }
    }
    if let Some(root) = env::var_os("T64_REPO") {
        let path = PathBuf::from(root)
            .join("experiments")
            .join("t64_quality")
            .join("rust")
            .join(script);
        if path.is_file() {
            return Ok(path);
        }
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(rust_dir) = manifest_dir.parent() {
        let path = rust_dir.join(script);
        if path.is_file() {
            return Ok(path);
        }
    }

    let mut starts = Vec::new();
    if let Ok(executable) = env::current_exe() {
        if let Some(parent) = executable.parent() {
            starts.push(parent.to_path_buf());
        }
    }
    if let Ok(cwd) = env::current_dir() {
        starts.push(cwd);
    }
    for start in starts {
        let mut dir = Some(start.as_path());
        while let Some(root) = dir {
            let path = root
                .join("experiments")
                .join("t64_quality")
                .join("rust")
                .join(script);
            if path.is_file() {
                return Ok(path);
            }
            dir = root.parent();
        }
    }
    Err(format!(
        "cannot find experiments/t64_quality/rust/{script}; set T64_REPO or T64_QUALITY_DIR"
    ))
}

pub(crate) fn run_driver(script: &str, args: &[String]) -> Result<(), String> {
    let driver = driver_path(script)?;
    let binary = env::current_exe().map_err(|e| format!("cannot locate current binary: {e}"))?;
    let python = env::var_os("T64_PYTHON").unwrap_or_else(|| {
        if cfg!(windows) {
            "python".into()
        } else {
            "python3".into()
        }
    });
    let status = Command::new(python)
        .arg(driver)
        .arg("--binary")
        .arg(binary)
        .args(args)
        .status()
        .map_err(|e| format!("cannot start {script}: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{script} exited with status {status}"))
    }
}

#[cfg(test)]
mod tests {
    use super::driver_path;

    #[test]
    fn locates_existing_dedup_driver() {
        let path = driver_path("g2_dedup_rust_v1.py").unwrap();
        assert!(path.is_file());
    }
}
