// Read the complete stream once, with one independently observed sector
// cache entry per cluster. FatFs never crosses a cluster by direct I/O.
use std::process::{Command, Stdio};

const FULL_NATIVE: &str = "443144f66687c37b1ca8efe9a84718955bebccbe8b55a51cf8198251118e80b9";
const FULL_PACKED: &str = "bd8fae0b29570d3965a3b109dc3b1d9486c29f6ce03eecea3555b8edb510b32b";
const USAGE: &str = "sc64-map-band (--port URI | --remote 127.0.0.1:PORT) map PATH FILE_BYTES 0";
type Failure = (u8, String);

fn exact(file: &mut FIL, dst: &mut [u8]) -> Result<(), Failure> {
    let mut count = 0;
    let rc = unsafe { f_read(file, dst.as_mut_ptr().cast(), dst.len() as UINT, &mut count) };
    if rc != OK || count as usize != dst.len() {
        return Err((1, format!("short read {} FRESULT={rc}",file.fptr)));
    }
    Ok(())
}

fn inspect(path: &CString, bytes: u64, start: u64, physical: bool) -> Result<String, Failure> {
    let mut file: FIL = unsafe { std::mem::zeroed() };
    match unsafe { f_open(&mut file, path.as_ptr(), FA_READ as BYTE) } {
        OK => (),
        FRESULT_FR_NO_FILE => return Err((3,"absent".into())),
        rc => return Err((1,format!("open FRESULT={rc}"))),
    }
    let result = (|| {
        if file.obj.objsize != bytes || file.obj.fs.is_null() || FF_FS_TINY != 0 || start != 0 {
            return Err((1,"file size, start or FatFs ABI".into()));
        }
        let (heap, spc, limit) = unsafe {
            let fs = &*file.obj.fs;
            (fs.database, u64::from(fs.csize), fs.n_fatent)
        };
        if !spc.is_power_of_two() || spc > 65536 {
            return Err((1,"cluster size".into()));
        }
        let mut block = vec![0u8; (spc*512).min(131072) as usize];
        let mut runs: Vec<(u64,u64)> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut child = Command::new("/Volumes/NVM/AI/Ops/bin/zhash").arg("-")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().map_err(io_error)?;
        let read: Result<(),Failure> = (|| {
            let mut input = child.stdin.take().unwrap();
            while file.fptr < bytes {
                let pos = file.fptr;
                let len = (bytes-pos).min(spc*512);
                let prefix = len.min(256) as usize;
                exact(&mut file,&mut block[..prefix])?;
                let cluster = file.clust;
                let lba = file.sect;
                let sectors = (len+511)/512;
                if cluster < 2 || cluster >= limit || !seen.insert(cluster) ||
                    lba != heap+u64::from(cluster-2)*spc || lba+sectors > (1u64<<32) {
                    return Err((1,format!("invalid cluster at byte {pos}")));
                }
                match runs.last_mut() {
                    Some((base,n)) if *base+*n == lba => *n += sectors,
                    _ => runs.push((lba,sectors)),
                }
                let mut remaining = len as usize;
                let mut copied = prefix;
                while remaining != 0 {
                    let n = remaining.min(block.len());
                    if copied < n { exact(&mut file,&mut block[copied..n])?; }
                    input.write_all(&block[..n]).map_err(io_error)?;
                    remaining -= n;
                    copied = 0;
                }
                if file.fptr != pos+len || file.clust != cluster {
                    return Err((1,format!("cluster changed at byte {pos}")));
                }
            }
            Ok(())
        })();
        let output = child.wait_with_output().map_err(io_error)?;
        read?;
        let text = String::from_utf8_lossy(&output.stdout);
        let hash = text.split_whitespace().next().unwrap_or("");
        let expected = match bytes { 239386336 => FULL_NATIVE, 245781504 => FULL_PACKED, _ => "" };
        if !output.status.success() || hash.len()!=64 || !hash.bytes().all(|b|b.is_ascii_hexdigit())
            || (physical && hash!=expected) || runs.iter().map(|r|r.1).sum::<u64>()!=(bytes+511)/512 {
            return Err((1,"full-file zhash or sector count mismatch".into()));
        }
        let spans: Vec<_> = runs.iter().map(|(lba,n)|format!("[{lba},{n}]")).collect();
        Ok(format!(r#"{{"bytes":{bytes},"sector":0,"spc":{spc},"runs":[{}],"zhash":"{hash}","released":true}}"#,spans.join(",")))
    })();
    let rc=unsafe { f_close(&mut file) };
    if rc!=OK { return Err((1,format!("close FRESULT={rc}"))); }
    result
}
