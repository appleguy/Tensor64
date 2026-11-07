//go:build windows

package main

import (
	"errors"
	"os"
)

// WRX80 is deliberately a watchdog-only deployment. The canonical budget
// admission writer stays Mac-side with an OS flock. Do not simulate that lock
// with an O_EXCL file on a shared SMB volume.
func lockLedger(*os.File) error {
	return errors.New("Windows build is watchdog-only: canonical ledger writes require Mac OS flock")
}
func unlockLedger(*os.File) error { return nil }
