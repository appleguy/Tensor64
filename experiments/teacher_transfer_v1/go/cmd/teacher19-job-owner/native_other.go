//go:build !windows

package main

import (
	"context"
	"errors"
)

const nativeSupported = false

func ownerIdentity() (identity, error) { return identity{}, errors.New("Windows only") }
func runNative(context.Context, request, string, func(identity) error) (uint32, error) {
	return 0, errors.New("Windows only")
}
