// Hold existing author-sabi admission locks, limiting author+critic to three.
package main

import (
	"fmt"
	"os"
	"path/filepath"
	"syscall"
)

// The existing FIFO pool has four author slots and the critic is capped at two.
// Holding author slots 1..3 leaves one author + two critic slots, and reserves
// the fourth W680 slot for the runner. Fail immediately instead of evicting work.
func reserve(dir string) ([]*os.File, error) {
	var files []*os.File
	for _, name := range []string{"slot-1.lock", "slot-2.lock", "slot-3.lock"} {
		f, err := os.OpenFile(filepath.Join(dir, name), os.O_RDWR, 0)
		if err != nil {
			release(files)
			return nil, err
		}
		if err = syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
			f.Close()
			release(files)
			return nil, fmt.Errorf("%s unavailable: %w", name, err)
		}
		files = append(files, f)
	}
	return files, nil
}
func release(files []*os.File) {
	for _, f := range files {
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		_ = f.Close()
	}
}
func main() {
	if len(os.Args) != 1 {
		fmt.Fprintln(os.Stderr, "no arguments accepted")
		os.Exit(2)
	}
	const dir = "/Volumes/NVM/Tensor64-Private/working/qa-pilot/local-slots/author-sabi"
	files, err := reserve(dir)
	if err != nil {
		fmt.Fprintln(os.Stderr, "reservation unavailable:", err)
		os.Exit(1)
	}
	defer release(files)
	// The proxy inherits the same locks; it cannot outlive this reservation.
	for _, f := range files {
		_, _, errno := syscall.Syscall(syscall.SYS_FCNTL, f.Fd(), syscall.F_SETFD, 0)
		if errno != 0 {
			fmt.Fprintln(os.Stderr, "cannot preserve reservation:", errno)
			os.Exit(1)
		}
	}
	const proxy = "/Volumes/NVM/Tensor64-Private/working/sabi-sc64-bin/sc64-proxy"
	fmt.Fprintln(os.Stderr, "reserved: author max 1, critic max 2; launching proxy")
	if err := syscall.Exec(proxy, []string{proxy}, os.Environ()); err != nil {
		fmt.Fprintln(os.Stderr, "proxy launch failed:", err)
		os.Exit(1)
	}
}
