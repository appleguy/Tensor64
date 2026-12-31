"""Generate a new read-only Mac entry from the in-place qualified drivers."""
import json
import os
from pathlib import Path
import subprocess
import sys

home = Path("/Users/tech/T64-build")
source = home/"sc64-raw-20261210/sw/deployer"
baseline = home/"sc64-create-new-20261228"
scratch = home/"sc64-create-new-scratch-20261228"
area = Path.cwd()
entry = area/"entry.rs"
for path, pin in (
    (baseline/"create_new.rs","f6d18a90a9b2d97129f240b13ce636acf8c543b6ec62471cdd95ec9345fb25aa"),
    (baseline/"build_entry.py","20cccdd0806c108122293cf0ba5658334ab82bebf68541e61c4fa8c1ebbae1d7"),
    (scratch/"sc64_scratch.rs","e7b0caba4b16d4c83baba6780375a919d40ec58137de3976ef9a717d7f4f164d"),
):
    if subprocess.check_output(["zhash",str(path)],text=True).split()[0] != pin:
        raise ValueError("driver changed: "+str(path))

base = (baseline/"create_new.rs").read_text()
driver = base[base.index("#[derive(Default)]"):base.index("fn byte_count")]
driver = driver.replace("self.card.read(", "self.card.file_read(").replace(
    "self.card.ioctl(", "self.card.file_ioctl(").replace("self.card.write(buffer, sector)", "2 // RES_WRPRT")
assert "self.card.file_read" in driver and "self.card.write" not in driver
head = base[:base.index("const USAGE")].replace("self, Read, Write","self, Write")
cli = base[base.index("fn run()"):base.index("    enum Command")] + r'''
    let [path, size, sector] = rest else { return Err((2, USAGE.into())); };
    let physical = route=="--port";
    let bytes = size.parse::<u32>().map(u64::from).map_err(|_|(2,USAGE.to_string()))?;
    let start = sector.parse::<u32>().map(u64::from).map_err(|_|(2,USAGE.to_string()))?;
    if command!="map" || !path.starts_with('/') || path.contains("..") ||
        (start+56)*512>bytes || (!physical && !address.starts_with("127.0.0.1:")) ||
        (physical && !matches!((bytes,start),(28672,0)|(245781504,93324))) {
        return Err((2,USAGE.into()));
    }
''' + base[base.index("    let path = CString"):base.index("    let result = match command")]
cli += '''
    let result = inspect(&path,bytes,start,physical);
    drop(mount);
    let status = status.borrow();
    if status.init_failure.is_some() || !matches!(&status.deinit,Some(Ok(()))) {
        return Err((1,format!("SD INIT {:?}, DEINIT {:?}",status.init_failure,status.deinit)));
    }
    println!("{}",result?);
    Ok(())
}
''' + base[base.index("fn main()"):]
module = json.dumps(str(source/"src/sc64/mod.rs"))
extension = json.dumps(str(scratch/"sc64_scratch.rs"))
mapper = sys.stdin.read()
if sys.argv[1:] in (["--full"], ["--dense"], ["--order"], ["--fold"], ["--top"], ["--pv"], ["--p5"], ["--hd4"], ["--hd3"], ["--hd2"], ["--p4"], ["--q4t"], ["--p3"], ["--hd"], ["--p2"], ["--st"]):
    cli = cli.replace("(start+56)*512>bytes", "start!=0 || bytes==0").replace(
        "(28672,0)|(245781504,93324)", "(239386336,0)|(245781504,0)")
    if "239386336" not in cli or "const FULL_NATIVE" not in mapper:
        raise ValueError("full mapper requires full.rs")
    # Bind name, size and content of the later images.
    later = {"--dense": ("/T64/V6PLAN01.BIN", 245781504, "520bef72ace29c41f789b6d6162937681ee0d73a458801ff6844b6b7e8c3189f"),
             "--order": ("/T64/TB28ORD.BIN", 211746816, "747241763b6597687c17c1fb50c2a0f8e282fb1e08673961b903eff6fcb147b4"),
             "--fold": ("/T64/TB28FLD.BIN", 223887360, "483c9c512c527110135700ac50a90667be81e5d6b8fdf0ad1ba9678312c827ab"),
             "--top": ("/T64/TB28TOP.BIN", 20165120, "b9be1ed41b79c8ae2542c2c6b3348b94b49e0ead5bea9e07da4f8fd15e907d43"),
             "--st": ("/T64/TB28ST.BIN", 23328256, "1d95720ad1c8ba96c73aaa52ac52b5f62274f68cf0f89ad9106829abd01bd9bd"),
             "--p2": ("/T64/TB28P2.BIN", 22923776, "53296ec6307d8873e398e109c8b055a33ff874c7c9a4d70efd276baef02f3db7"),
             "--hd": ("/T64/HAIDASS.BIN", 105089024, "bb0e9521fe71b8c54d1ad9aed1972cba0985e4a6e1bc6e196c10ee115093dc7a"),
             "--p3": ("/T64/TB28P3.BIN", 21592576, "404622f7503995b0298f2fa866c78eeec71db366befdb282242cda96021a8d15"),
             "--q4t": ("/T64/TB28Q4T.BIN", 217939968, "2ed35af960650e412c1b418c623ff303f780a7d5cc7801777a60750a4948f1a4"),
             "--p4": ("/T64/TB28P4.BIN", 22258176, "9319d126161461cd7f365f4008576e461d18d9905cadc92e93fc5e2aa2b1ed50"),
             "--hd2": ("/T64/HAIDASS2.BIN", 111139328, "fa0515b61fa4667c9c6ef0bfccbd81bc9abd48af9b54e1f1996abe950e217b98"),
             "--hd3": ("/T64/HAIDASS3.BIN", 111139328, "e110ac4ae29ff30cd4a37038b4cd9dd4ab217db124b0e7031691a02816464d38"),
             "--hd4": ("/T64/HAIDASS4.BIN", 111286784, "462056b4b557f8f8df95b34272ed445e200e56c6d43e65dae4811d5b3111fd27"),
             "--p5": ("/T64/TB28P5.BIN", 22923776, "fc7ee5c9feab212d080628cf9d09454655f38af83991ebab63b4346fd46c021d"),
             "--pv": ("/T64/TB28PV.BIN", 22923776, "029f9bf0c1603416558daee32ba9572bcaeef4d780035cbb56bf97bb1157a170")}
    if sys.argv[1] in later:
        name, size, pin = later[sys.argv[1]]
        selector = "!matches!((bytes,start),(239386336,0)|(245781504,0))"
        expected = 'match bytes { 239386336 => FULL_NATIVE, 245781504 => FULL_PACKED, _ => "" }'
        if cli.count(selector) != 1 or mapper.count(expected) != 1:
            raise ValueError("unexpected full mapper identity checks")
        cli = cli.replace(selector, f'(path!="{name}" || bytes!={size})')
        mapper = mapper.replace(expected, json.dumps(pin))
elif sys.argv[1:] == ["--up"]:
    mapper = mapper.replace("3fa4a83810c44d89cef73b3d54e7d0aaad56da1571ebe6facf8bee2fea76d01b",
                            "54e6b1f74c22166aac69bbf134442ee1a336d2fe401b1beec9593be5c90f41af")
    cli = cli.replace("(245781504,93324)", "(245781504,104226)")
    if "54e6b1f74c22166a" not in mapper or "104226" not in cli:
        raise ValueError("missing up-band identity")
elif sys.argv[1:]:
    raise ValueError("expected --full, --dense, --order, --fold, --top, --pv, --st, --p2, --hd, --p3, --q4t, --p4, --hd2, --hd3, --hd4, --p5, --up or no arguments")
entry.write_text(f"mod sc64 {{ include!({module}); include!({extension}); }}\n"
                 +head+driver+mapper+cli)
subprocess.run(["cargo","rustc","--offline","--locked","--bin","sc64deployer","--",
                "-A","dead_code",f"--emit=link={area/'sc64-map-band'}"],cwd=source,
               env={**os.environ,"CARGO_TARGET_DIR":str(area/"target"),
                    "RUSTC_WORKSPACE_WRAPPER":str(baseline/"build_entry.py"),
                    "SC64_CREATE_NEW_ENTRY":str(entry)}, check=True)
