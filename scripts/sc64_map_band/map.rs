// Read-only FatFs entry. The build supplies .322's relocated SC64 data driver.
use std::process::{Command, Stdio};

const BAND: &str = "3fa4a83810c44d89cef73b3d54e7d0aaad56da1571ebe6facf8bee2fea76d01b";
const USAGE: &str = "sc64-map-band (--port URI | --remote 127.0.0.1:PORT) map PATH FILE_BYTES FILE_SECTOR";
type Failure = (u8, String);

fn inspect(path: &CString, bytes: u64, start: u64, physical: bool) -> Result<String, Failure> {
    let mut file: FIL = unsafe { std::mem::zeroed() };
    match unsafe { f_open(&mut file, path.as_ptr(), FA_READ as BYTE) } {
        OK => (),
        FRESULT_FR_NO_FILE => return Err((3, "absent".into())),
        rc => return Err((1, format!("open FRESULT={rc}"))),
    }
    let result = (|| {
        if file.obj.objsize != bytes || file.obj.fs.is_null() || FF_FS_TINY != 0 {
            return Err((1, "file size or FatFs ABI".into()));
        }
        let (heap, spc, limit) = unsafe {
            let fs = &*file.obj.fs;
            (fs.database, u64::from(fs.csize), fs.n_fatent)
        };
        if spc == 0 || unsafe { f_lseek(&mut file, start * 512) } != OK || file.fptr != start * 512 {
            return Err((1, "seek failed or clipped".into()));
        }
        let mut packet = [0u8; 28672];
        let mut runs: Vec<(u64, u64)> = Vec::new();
        for (i, sector) in packet.chunks_exact_mut(512).enumerate() {
            // A partial read goes through the FIL sector cache (FF_FS_TINY=0).
            // Whole-sector direct I/O would leave FIL.sect unrelated to the read.
            for half in sector.chunks_exact_mut(256) {
                let mut n = 0;
                let rc = unsafe { f_read(&mut file, half.as_mut_ptr().cast(), 256, &mut n) };
                if rc != OK || n != 256 {
                    return Err((1, format!("short read {i} FRESULT={rc}, n={n}")));
                }
            }
            let pos = start + i as u64;
            let lba = file.sect;
            if file.fptr != (pos + 1)*512 || file.clust < 2 || file.clust >= limit ||
                lba > u32::MAX as u64 || lba != heap + u64::from(file.clust-2)*spc + pos%spc ||
                runs.iter().any(|&(base,len)| (base..base+len).contains(&lba)) {
                return Err((1, format!("invalid file sector {pos}")));
            }
            match runs.last_mut() {
                Some((base, count)) if *base+*count == lba => *count += 1,
                _ => runs.push((lba, 1)),
            }
        }
        let mut child = Command::new("/Volumes/NVM/AI/Ops/bin/zhash").arg("-")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().map_err(io_error)?;
        let sent = child.stdin.take().unwrap().write_all(&packet);
        let output = child.wait_with_output().map_err(io_error)?;
        sent.map_err(io_error)?;
        let output_text = String::from_utf8_lossy(&output.stdout);
        let hash = output_text.split_whitespace().next().unwrap_or("");
        if !output.status.success() || hash.len()!=64 || !hash.bytes().all(|c|c.is_ascii_hexdigit())
            || (physical && hash!=BAND) {
            return Err((1, "publisher band zhash mismatch".into()));
        }
        let spans: Vec<_> = runs.iter().map(|(lba,n)|format!("[{lba},{n}]")).collect();
        Ok(format!(r#"{{"bytes":{bytes},"sector":{start},"spc":{spc},"runs":[{}],"zhash":"{hash}","released":true}}"#,spans.join(",")))
    })();
    let rc = unsafe { f_close(&mut file) };
    if rc!=OK { return Err((1, format!("close FRESULT={rc}"))); }
    result
}
