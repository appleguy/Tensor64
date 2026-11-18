# W680 → flux: boot fallback and Tensor64 acceptance (b-g1grt)

**Scope:** Decision/runbook only; not permission to reboot, edit Windows,
write partitions, or start new host jobs. Web W680 owns the existing
migration attempt. Preserve the Windows boot path, Disk1 Intel P4600 D:
and the recovery VHDX. Neither GPU is admitted before cutover.

## Pick one boot path at a time

1. **Finish the existing H5Viewer local-ISO attempt first.** Do not start
   a second KVM or another server-side Redfish insert. Local file media
   and server-side NFS/CIFS media are different paths on applicable
   firmware; availability of the former must be verified in the actual
   H5Viewer UI. [ASRock Rack IPMI manual](https://www.asrockrack.com/support/IPMI.pdf)
   documents USB visibility tied to KVM-session lifetime in Power Save
   mode. Keep the session alive and first prove Windows reports a
   separate virtual optical device with nonzero capacity and can read
   its ISO label/files. Mounted/accepted at the BMC alone is not proof;
   no reboot on that evidence. Do not toggle global BMC options just to
   test this. Zero-byte SanDisk and repeated AMI 408 are not a mount.
2. **Prefer a replacement, known-good external USB if physical hands
   are available.** Verify the signed checksum list and pinned
   [26.04.1 release image](https://releases.ubuntu.com/26.04.1/), identify
   removable media by size and serial off-host, and read back the ISO
   byte range after imaging. Verify media on a different host before the
   existing single-writer migration lane chooses a one-time UEFI boot.
   No changes to C:, D:, ESP or permanent boot order for the media test.
3. **Remote alternative: UEFI PXE on an isolated host-facing link or an
   authorized existing DHCP service.** Ubuntu's [amd64 live-server
   netboot runbook](https://ubuntu.com/server/docs/how-to/installation/how-to-netboot-the-server-installer-on-amd64/)
   uses signed UEFI bootloader, TFTP for boot artifacts, then HTTP for
   the ISO. Use kernel and initrd from the same pinned ISO and a
   host-MAC-specific policy or physically isolated segment, not a
   second DHCP server on the production LAN or the BMC network.
   First show the installer boot menu via one-time UEFI boot, with no
   autoinstall/no storage commit; this tests transport independently.
   If host NIC PXE, VLAN/DHCP control, or an authorized one-time
   boot isn't proven, stop rather than improvise with the Windows ESP.
   If using the server ISO for bootstrap, separately qualify the chosen
   ZFS-root installation mechanism; server netboot does not prove that
   the Desktop ISO or a specific dual-boot ZFS layout works.

For install, compare Windows and Linux inventory by **serial, WWN/GPT
disk and partition identities**, not Disk0/Disk1 or /dev/nvme order.
Pin the exact unallocated byte interval on the Windows disk after the
authorized shrink. Never select erase-disk/guided ZFS or a wildcard
disk match: [Subiquity's layout defaults](https://canonical-subiquity.readthedocs-hosted.com/en/latest/reference/autoinstall-reference.html#storage)
can target a whole disk. Rehearse exact installer/image and explicit
storage plan against throwaway disks; review proposed geometry before
commit. Keep D: and VHDX outside any install inputs, imports or writes.
Validate one Windows recovery boot and return to installed Linux; do
not treat live media or a transient SSH banner as cutover.

## Installed-Linux handoff

1. Require SSH host-key verification for `flux`, `/etc/os-release`,
   `findmnt /` showing installed ZFS root (not an overlay), `zpool status -x`,
   and repeatable boot plus logs/inventory proving existing Windows
   and protected D: geometry unchanged. Do not mount D: in Linux.
2. Hold admission while mapping both NVIDIA GPUs by UUID and PCI slot;
   record GPU memory, firmware/driver, kernel, CUDA, PCIe width, free
   local storage, and `nvidia-smi topo -m`. Stage a Linux-native
   Tensor64 checkout and Python/Torch/CUDA env pinned to an approved
   baseline. Transfer model-only artifacts from canonical Vault/repo
   hashes to a separate dataset, verify at destination, keep production
   writes/logs local, and leave Windows .bat files/queue disabled.
   Start with a bounded single-3090 eval on an immutable checkpoint;
   verify exact panel/hash and expected output with no training writes.
3. Measure open-driver P2P independently. Record
   `nvidia-smi topo -p2p p`, CUDA peer capability/enable in **both**
   directions, then data-correct peer copies and measured bidirectional
   bandwidth versus an explicit host-staged control. [NVIDIA's NCCL
   guidance](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)
   warns that topology status alone is insufficient. Open modules are
   not proof of GeForce peer access. If unsupported or unstable, use
   single-GPU/host staging; do not change IOMMU, ACS, Secure Boot or
   out-of-tree driver patches as an automatic follow-up.
4. **Tensor64 primary owns scheduling after cutover.** No auto-resume of
   inference on Linux boot. Allow an idle loan only by explicit
   time-bounded reservation of named GPU UUIDs, CPU/RAM/I/O caps and
   a reclaim owner. Check existing and pending Tensor64 admissions
   before loan; idle utilization by itself is not release. Borrower
   stops accepting requests on reclaim or expiry, drains within a
   bounded grace period, then reports process exit and memory released.
   Reclaim uses a serial admission fence checked by both launch paths;
   if any path bypasses the fence, or release receipt is missing, do not
   admit a competing job. No forced termination by default. Log issuer,
   scope, expiry, queue state and release evidence. Keep WRX80 GPU2
   lease and WRX80 GPU0/1 outside W680 lease-back entirely.

### P2P acceptance executable

[`flux_peer_canary.cu`](flux_peer_canary.cu) is a bounded diagnostic,
not a service. Compile on a supported CUDA/compiler/OS combination
(`nvcc -std=c++17 -arch=sm_86 -Xcompiler=-Wall,-Wextra,-Werror -o flux-peer-canary flux_peer_canary.cu`;
use an explicit supported `-ccbin` if necessary). CUDA 13.5.37 with
g++-13 built a Linux ELF and passed missing/duplicate-argument exit-64
checks on WRX80 without touching a GPU. CUDA 12.8 was incompatible with
that host's default GCC/glibc headers; do not bypass its compiler guard.
W680 device behavior has not been tested.

Only after verified installed Linux, both GPUs idle, and one exclusive
two-UUID canary lease, record the open driver/module evidence and
topology, then run from the Linux checkout, setting the two variables
from the lease in its allowed order:

```bash
CUDA_VISIBLE_DEVICES="$GPU_A,$GPU_B" timeout --kill-after=10s 90s \
    ./flux-peer-canary "$GPU_A" "$GPU_B"
```

Each direction verifies a 32 MiB pinned-host staged control separately;
the peer measurement executes a kernel on the source GPU that writes
the destination GPU's allocation directly, then checks every word.
This cannot accidentally qualify an implicit host-staged CUDA copy.
Rates are sequential per-direction payload rates, not simultaneous
duplex throughput or production speed. Require exit zero and both
`direct_peer_write_verified=1` receipts before enabling a peer path.
Exit 2 means peer capability was unavailable in at least one direction;
exit 1, timeout or corruption also deny P2P but don't deny independent
single-GPU use after its own checks. Save exit status and log; no
automated retry/driver/power changes.

### Read-only installed-system snapshot

After independently verifying the SSH host key and completing the
migration lane's Windows/geometry receipts, run
`python3 flux_preflight.py --protected-serial "$P4600_SERIAL"` on
installed `flux`, using the protected disk's serial from the verified
Windows inventory. It gates on Ubuntu 26.04 family, installed ZFS root
and healthy pool, present/unmounted protected disk and descendants, and
the exact model pair with distinct GPU UUIDs/PCI addresses, disabled
display activity and no observed CUDA compute processes. It does not
mount or read the VHDX, change services, prove a GPU empty across time,
or authorize a lease. Check the reported UUIDs against the admission
receipt under the scheduling fence before launching anything; snapshot
success is not a release receipt. Verify exact installed image and open
module separately, and use the P2P executable only if explicitly
admitted. Probe failures leave admission closed; do not automatically
change settings to satisfy it.

## One-time live-server console recovery (offline handoff)

The migration lane's H5Viewer result shows the host enumerated and read
the streamed ISO; it does not prove Linux userspace was reached. A black
KVM after kernel handoff is consistent with a display-mode handoff, but
is not a boot-failure diagnosis. Only `web-w680-shrink` controls boot,
BMC and disks before installed-Linux handoff. Keep PXE offline. This is
a sourced fallback to try, not tested on W680 by Tensor64 Lead.

- Use the verified existing H5Viewer local ISO stream. On the chosen
  GRUB entry, press `e`; on the existing `linux .../vmlinuz` line,
  remove `quiet`/`splash` if present and put
  `nomodeset console=tty0 systemd.show_status=1` **before** the
  existing `---`. Leave the initrd, existing media args and storage
  untouched; boot the edited entry once with Ctrl-X or F10. No
  `autoinstall` argument or saved GRUB change. Linux's
  [nomodeset documentation](https://docs.kernel.org/admin-guide/kernel-parameters.html#nomodeset)
  describes firmware-framebuffer fallback: it does not select AST over
  NVIDIA or restore a framebuffer the firmware didn't leave available.
  [systemd.show_status](https://www.freedesktop.org/software/systemd/man/latest/systemd.html)
  adds userspace progress rather than changing modes.
- If KVM stays black, use serial **only** if the existing SOL path and
  UART/speed are actually mapped. The
  [ASUS BIOS manual, §7.11](https://dlcdnets.asus.com/pub/ASUS/mb/LGA1700/Pro_WS_W680-ACE_IPMI/E23138_Pro_WS_W680-ACE_BIOS_Manual_EM_V2_WEB.pdf)
  documents two firmware redirection choices, not their Linux tty
  mapping. When the proven mapping is, for example, ttyS1 at 115200
  8N1, append `console=ttyS1,115200n8` after `console=tty0` before
  `---`. This is an example, not a W680 probe result. Match the
  known SOL baud/format; do not guess ttyS0 or enable/change BMC or
  firmware redirection as a side effect. See the
  [Linux serial console](https://docs.kernel.org/admin-guide/serial-console.html).
- To tell a headless boot from a hang, check the existing DHCP lease
  view for the **host NIC MAC** and a timestamp after this boot.
  The BMC MAC/IP and previous Windows IP are not proof of installer
  networking. If a local/serial shell is visible, `ip -br address`,
  `cat /proc/cmdline` and `ls /var/log/installer` distinguish active
  userspace from an old lease. A new lease alone proves neither
  Subiquity nor disk readiness. Canonical's
  [installer SSH instructions](https://github.com/canonical/subiquity/blob/main/doc/tutorial/operate-server-installer.rst#connecting-to-the-installer-over-ssh)
  and [security notes](https://github.com/canonical/subiquity/blob/main/doc/explanation/security-overview.rst)
  describe per-boot credentials shown on an accessible console after
  networking. Verify that session's host-key fingerprint; never reuse
  Windows credentials or mail the installer password. If no video,
  proven serial, or authenticated live SSH, stop without a storage step.

### Linux production and P2P are separate admissions

On the installed host and only after handoff, record the **loaded** module
flavor/version from `/proc/driver/nvidia/version` and, as a cross-check,
`modinfo -F license nvidia`; the latter identifies the on-disk module.
Pin `uname -r`, driver and CUDA/Torch, then record GPU UUID-to-PCI mapping.
The [NVIDIA open-module README](https://github.com/NVIDIA/open-gpu-kernel-modules)
documents supported architectures and matching user-space components;
it does not guarantee CUDA peer support for the 3090/3070 pair.

Start by qualifying Tensor64 on the 3090 alone after its own admitted
smoke. Keep the 3070 and LLM lease-back fenced until separately admitted.
If the exclusive two-UUID peer canary passes, qualify the actual
two-device workload against the same workload and UUID order with
[`NCCL_P2P_DISABLE=1` as a per-process control](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-p2p-disable)
if it uses NCCL. Compare end-to-end throughput, output correctness and
peak memory; do not enable P2P globally from topology or the microbench
alone. A peer failure is not a reason to flip ACS/IOMMU or patch the
driver. Single-GPU production remains the fallback.

### Headless rescue: use live cloud-init, not paused autoinstall

The [VUART driver's source and board notes](https://github.com/philrosenthal/aspeed-pci-vuart-dkms)
identify the W680-ACE IPMI's AST2600 PCI function `1a03:2402`.
Its IPMI-card SOL/COM2 at 115200 8N1 is distinct from Intel AMT
SOL/COM1, and **neither firmware name determines the Linux tty number**.
Firmware output can work even when the stock kernel doesn't register
the VUART. Ubuntu 26.04 kernel 7.0 is listed as a VM build/load check,
not this board's Ubuntu result. This explains a possible *serial*
handoff failure, not the separate graphical KVM symptom. No driver
install, module injection, BIOS or BMC changes for the rescue.

**Do not use Subiquity `early-commands` as the SSH safety interlock.**
Canonical's [reference](https://canonical-subiquity.readthedocs-hosted.com/en/latest/reference/autoinstall-reference.html#early-commands)
says early commands run before device probing and the installer rereads
the configuration after completion. Omitting storage is not a read-only
mode (a single-disk install can default to LVM). A pause that later
returns, is bypassed, or is fetched from the wrong seed is inappropriate
on this dual-boot target. An installed-system `autoinstall.ssh` stanza
also isn't a live SSH configuration.

Instead, **rehearse only** the exact ISO in an isolated VM with no
writable target disks, a separate read-only `CIDATA` seed and no network
seed server. The [NoCloud datasource](https://docs.cloud-init.io/en/latest/reference/datasources/nocloud.html)
takes `user-data` and `meta-data` at the seed root. Canonical's
[live/target distinction](https://canonical-subiquity.readthedocs-hosted.com/en/latest/explanation/cloudinit-autoinstall-interaction.html)
places standalone cloud-config keys in the ephemeral environment.
Example **VM template**, with a fresh instance ID in `meta-data`:

```yaml
#cloud-config
users:
  - default
  - name: flux-rescue
    lock_passwd: true
    ssh_authorized_keys:
      - "<one approved temporary public key>"
ssh_pwauth: false
disable_root: true
```

There is no `autoinstall` key or kernel argument, no `runcmd`,
no storage/network rewrite, no sudo grant, and no private key in the
seed. Test default media boot and console handoff, cloud-init success,
public-key login and password refusal, and that the installer waits for
human input. Record the RAM-overlay live root, verify the SSH host key
through a trusted console, and verify it remains interactive without an
install start. Do not assume how a specific image handles credential
settings until this passes. A seed must coexist with the still-mounted
server ISO; do not swap out the streaming CD or assume H5Viewer's floppy
slot works. If no separately supported seed transport or trusted
host-key verification, do not use this path on W680. Nothing here is
admission to boot the target or touch its disks.

#### Isolated rehearsal, 2026-11-18: live SSH passed; W680 transport unverified

- Local Apple Silicon Mac, QEMU 11.1.3 x86_64 TCG/q35. Used the
  Ubuntu 26.04.1 amd64 live-server ISO (SHA-256
  `cc8a95cde20f6ced61a322420de00f10cc3c90ced545daa46cb9c1a117f1d927`),
  its exact Casper kernel and initrd (7.0.0-30-generic), and a second
  CD with the plain cloud-config above. Direct kernel boot with
  `boot=casper nomodeset console=ttyS0,115200n8 ---` bypassed GRUB.
  Both CDs were read-only, with no writable guest disk and restricted
  user networking forwarding SSH only through Mac loopback.
- The VM acquired DHCP. Cloud-init found NoCloud on `/dev/sr1` and
  created the ephemeral account. Key login succeeded with only the
  account's own group and no passwordless sudo. SSH advertised only
  public-key authentication for the rescue, installer, and root
  usernames. Cloud-init finished with no fatal errors but reported
  duplicate recoverable warnings about not unlocking the installer
  account; do not report this as a warning-free boot.
- Guest root was the `/cow` overlay, `/cdrom` was ISO9660 on
  `/dev/sr0`, and the only non-loop block devices were two read-only
  CD-ROMs. No `/autoinstall.yaml`. Subiquity's local status endpoint
  returned `WAITING`, `interactive: true`, and an empty confirming
  tty twice without any installer interaction.
- The SSH fingerprint agreed with the guest's public-key file over
  the exclusive QEMU loopback listener. This is not an independent
  trusted-console pin; none was captured on VM serial. The VM and
  loopback listener were stopped, and the throwaway key and seed
  were removed. This proves live SSH without autoinstall in the VM,
  not W680 GRUB, graphical console, SOL, seed transport, or host
  identity. Do not try the separately staged network seed whose
  README passes `autoinstall`: interactive sections are not a
  storage interlock. W680 remains untouched and under the existing
  hardware owner.

### Shrink-to-service handoff: evidence and order (am-10027)

- **WinPE and installer remain single-controller work.** Wait for the WinPE
  terminal receipt. Before installing, the existing Web controller records
  the post-shrink exact sector start/end, disk serial and partition GUIDs,
  bootable Windows, and unchanged P4600/ESP/recovery partition geometry.
  170.29 GiB is a requested C: size, not proof of a free extent. Guided
  whole-disk ZFS and any proposal without an explicit disk/interval map are
  no-go. If the chosen installer cannot show and honor that map, keep the
  verified live media as rescue only and stop before storage confirmation.
- **Installed Linux does not by itself release the GPU fence.** Web hands off
  a trusted SSH host key, installed ZFS and return-boot evidence, identity
  of untouched protected media and explicit end of sole migration control.
  The updated snapshot now checks all imported pools with
  [OpenZFS 2.4 flat status JSON](https://openzfs.github.io/openzfs-docs/man/v2.4/8/zpool-status.8.html),
  mapping vdev paths (including cache, log, special and spare devices) into
  the full block inventory. An unmounted P4600 is still a no-go if any of
  its devices appears in an imported pool. Unknown paths, file vdevs and
  unexpected format fail closed. This does not replace the before/after
  partition receipt or certify prior disk writes. Tested against offline
  fixtures only.
- **Two independent GPU decisions.** First, under a 3090-only Tensor64
  reservation, run one read-only fixed-panel smoke on a hash-pinned
  checkpoint; keep outputs on Linux, never D:. Then, separately and when
  both UUIDs are available, run the bounded open-module peer canary above.
  Save the module identity, driver/CUDA ABI, UUIDs, topology, both copy
  controls and exit status. No global peer enable; a peer failure leaves
  the known-good single-3090 configuration intact.
- **Lease-back stays disabled unless both launchers use the same enforcing
  admission path.** Prove one conflicting Tensor64/LLM claim is denied at
  admission, not just logged. Offer 3070-only first (one bounded LLM service);
  do not loan the 3090 while a Tensor64 reservation or waiting job needs it.
  Record UUID, service, expiry, drain deadline, and reclaim owner. On
  reclaim/expiry: close new admissions → drain active requests → stop
  service → verify process exit, GPU idle and formal lease return → admit
  Tensor64. If a step fails, keep that UUID fenced and surface the failing
  receipt; never treat timeout or observed idleness as return. No broker
  deployment or host-side test was performed here.
