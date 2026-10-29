package main

import (
	"strconv"
	"testing"
)

func TestRefreshRungsChangeOnlySelectedDelayByte(t *testing.T) {
	const boot = uint32(0x00013634) // bit 16 is dynamic; boot delay fields are 52/54.
	cases := []struct {
		field string
		value int
		mask  uint32
	}{
		{"clean", 51, 0x000000FF}, {"clean", 50, 0x000000FF},
		{"clean", 49, 0x000000FF}, {"clean", 48, 0x000000FF},
		{"dirty", 53, 0x0000FF00}, {"dirty", 52, 0x0000FF00},
		{"dirty", 51, 0x0000FF00}, {"dirty", 50, 0x0000FF00},
	}
	for _, tc := range cases {
		t.Run(tc.field+"/"+strconv.Itoa(tc.value), func(t *testing.T) {
			got, err := refreshCandidateWord(boot, tc.field, tc.value)
			if err != nil {
				t.Fatal(err)
			}
			if (got^boot)&^tc.mask != 0 {
				t.Fatalf("candidate %08x changed bits outside %08x of boot %08x", got, tc.mask, boot)
			}
			shift := uint(0)
			if tc.field == "dirty" {
				shift = 8
			}
			if actual := (got & tc.mask) >> shift; actual != uint32(tc.value) {
				t.Fatalf("selected byte = %d, want %d", actual, tc.value)
			}
		})
	}
}

func TestRefreshRungRejectsOutOfEnvelopeValues(t *testing.T) {
	for _, rung := range []string{"clean:52", "clean:47", "dirty:54", "dirty:49", "other:51"} {
		if _, _, err := parseRung("ri-refresh", rung); err == nil {
			t.Errorf("parseRung(%q) unexpectedly succeeded", rung)
		}
	}
}
