# NVM on WRX80 — SMB 3.1.1 transparency check

Verified 2026-11-21T05:55Z by `tensor64` (Gas City Studio) on the Mac Pro, read-only on
the WRX80 mount except a throwaway scratch round-trip. Owner requirement: NVM transparently
mounted on WRX, specifically SMB 3.11 on both hosts, not macOS built-in SMB, not NFS.

**Result: already satisfied.** No configuration change was needed or made.

## Evidence

| Requirement | Measured |
|---|---|
| Server is not macOS built-in | `com.apple.smbd => disabled`; `smbstatus` reports `Samba version 4.25.1`; processes run `/opt/homebrew/sbin/samba-dot-org-smbd --configfile=/opt/homebrew/etc/smb-nvm.conf` supervised by zagent `process-compose` (`ops/host/root.yaml`) |
| SMB 3.1.1 floor on server | `smb-nvm.conf`: `server min protocol = SMB3_11`, `server max protocol = SMB3_11`, `smb ports = 445`, netbios off, `server multi channel support = yes` |
| Floor actually enforced | from WRX: `mount -o vers=3.0` → `mount error(95): Operation not supported`; `vers=3.1.1` → mounts. (`testparm` prints the normalized alias `SMB3`; the 3.0 rejection proves the real floor) |
| Every host on 3.1.1 | `smbstatus`: all four live sessions `SMB3_11` — 10.0.1.200 (WRX), 10.0.2.2, 10.0.2.100, 10.0.1.68 |
| Not NFS | `findmnt` shows only `cifs`; fstab comment `NFS retired` |
| Client mount options | `vers=3.1.1,multichannel,max_channels=4,cache=strict,nofail,_netdev,x-systemd.automount,uid=1000,gid=1000,file_mode=0666,dir_mode=0777` |
| `/Volumes/NVM` always exists | fstab-generated `Volumes-NVM.automount` (`timeout=0`, never idle-expires); directory persists at 0777 tech:tech |
| Transparent on access | `umount /Volumes/NVM` then plain `ls /Volumes/NVM` → re-mounted automatically (no manual step) |
| Read/write for scripts | create → read → rename → delete from WRX as user `tech`, files land `tech:tech` |

## Four semantic gaps that are inherent to SMB (not config bugs)

1. **git over the share is unusable.** `git status --porcelain` in the canonical Tensor64
   checkout from WRX: 55 s cold, >120 s on a second run; also reported 1 dirty line where
   the Mac sees a clean tree (false dirty). Any guard or script that runs git must run on
   the Mac, not through `/Volumes/NVM`.
2. **Case-insensitive.** NVM is APFS (case-insensitive). Creating `caseprobe.txt` beside
   `CaseProbe.txt` from WRX silently overwrote the same file (1 directory entry, second
   content). Linux scripts must not rely on case-distinct names on NVM.
3. **Symlinks cannot be created from Linux** (`Operation not supported`); existing ones
   read through fine (Samba `follow symlinks = yes`), but `readlink` is unavailable.
   Example: `/Volumes/NVM/AI Agent Runtime` resolves.
4. **flock is not cross-host.** WRX held `LOCK_EX` on a shared file; a local Mac process
   acquired the same file immediately. SMB byte-range locks bind SMB clients only; local
   Mac processes bypass them. Never use flock on NVM for Mac↔WRX mutual exclusion
   (the SC64 supervisor lock lives in `/tmp`, so it is unaffected).

## Windows boot of WRX80

Not verifiable from the Linux boot; no change needed: the server enforces 3.1.1, so a
Windows client cannot negotiate lower. `\\10.0.1.100\NVM` → `N:` remains the Windows face
of the same share.

## Not changed

Nothing: no mount option edited, no Samba setting touched, no service restarted, no NFS.
The only writes were one scratch round-trip directory and one case/symlink probe, both removed.
