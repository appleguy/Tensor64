# Finite Windows command owner for teacher19

This component runs one Windows executable under an unnamed Job Object. It does
not admit a GPU job, authenticate a mount, build a runtime, run the teacher pair,
or release the allocator lease. The pair runner is still disabled until those
bindings are implemented. No service, scheduler task or persistent daemon is
installed.

The child is created suspended, assigned to the job, recorded by PID and creation
time, and only then resumed. Job breakaway is not enabled. Cancellation and the
deadline terminate the job and wait up to five seconds for zero active job
processes. Even successful root exit retires remaining descendants. Closing the
owner's last non-inherited job handle also kills the job. This contains ordinary
CreateProcess descendants; commands that delegate work through WMI or unrelated
services are unsupported. See Microsoft's [Job Objects documentation](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects)
and [process assignment API](https://learn.microsoft.com/en-us/windows/win32/api/jobapi2/nf-jobapi2-assignprocesstojobobject).

Build from `experiments/teacher_transfer_v1/go` for W680's observed i9-12900K:

```sh
GOOS=windows GOARCH=amd64 GOAMD64=v3 go build -trimpath -o /PRIVATE/NVM/PATH/teacher19-job-owner.exe ./cmd/teacher19-job-owner
```

Put the immutable executable in a stable local Windows runtime directory, not a
lane worktree. Preserve and compare its SHA256 on Mac NVM and Windows before use.
Its attempt directory must be new, on local NTFS, with an existing trusted parent.
It is never reused, including after a crash. Logs and status are private outputs;
the outer runner must preserve and verify them on canonical NVM.

A request is JSON, with no shell command string. Arguments exclude argv[0]:

```json
{
  "attempt": "t19.example.sqqwen.export",
  "deadline": "2026-11-14T00:00:00Z",
  "application": "D:\\verified-runtime\\python.exe",
  "args": ["-B", "D:\\verified-source\\export.py"],
  "cwd": "D:\\verified-source",
  "env": {"CUDA_VISIBLE_DEVICES": "GPU-a2f24189-1da3-8b2b-db58-abba5a12904c"}
}
```

These paths are examples, not an existing verified runtime. The external
admission adapter must check the actual current lease/holder/UUID and vacancy,
original source/input receipts, trusted runtime and storage bindings before
execution. Set the command deadline before the lease ends, reserving at least
the five-second termination grace plus transport and mirror time. Lease expiry
does not stop this program; the command deadline does. The deadline is converted
to a local timer and checked every 100 ms while the child is running. A missing
or stuck filesystem/kernel API is not promised a hard real-time bound.

```powershell
# Default and validation only: no child or attempt directory is created.
& $ownerExe
& $ownerExe --request $requestFile

# Explicit execution, only after the outer runner admits the command.
& $ownerExe --execute --request $requestFile --dir $newAttemptDirectory

# Read the record, then request cancellation for exactly that attempt/owner.
& $ownerExe --status --dir $attemptDirectory --attempt $attemptId
& $ownerExe --cancel --dir $attemptDirectory --attempt $attemptId --owner-id $ownerId
```

`--status` reads persisted state; it is not a fresh process liveness check. An
owner crash may leave `running` in that record. Verify live owner PID and exact
`created_utc` against Windows `Get-Process` / `StartTime` when needed; never kill
a discovered PID without that match. `--cancel` writes an attempt-specific
request, not a success receipt. The local owner checks it every 100 ms. Wait for
terminal status and job quiescence before handback. A mismatched owner/attempt
cannot cancel a different run. The random owner ID is a collision fence, not a
cryptographic approval or allocator credential.

Disconnecting the Mac SSH session does not extend the local command deadline.
If the owner survives disconnect, its local timer remains; if it is terminated,
the job handle closes. No Mac-side timeout is used as evidence that remote work
stopped. External termination should target only the owner with matching PID
and creation time. The owner does not enumerate or terminate bystander PIDs.

Focused checks:

```sh
go test -race ./cmd/teacher19-job-owner
GOOS=windows GOARCH=amd64 GOAMD64=v3 go test -c -o /PRIVATE/NVM/PATH/job-owner.test.exe ./cmd/teacher19-job-owner
```

Run the hash-verified test executable on Windows with `-test.v -test.timeout=45s`.
The native cases use CPU-only child processes and check a real grandchild,
bystander survival, cancellation, deadline, owner crash, root exit, assignment
before execution, argument round trips, terminal exit status and one-use attempt
reservation. Cross-compilation alone is not execution validation.
