package main

import "testing"

func TestInventoryContextBound(t *testing.T) {
	data := []byte(`{"schema":"g3-linked-evidence-inventory-v1","status":"INCOMPLETE_NOT_A_DEPLOYMENT_LAYOUT","context_length":128,"elf_sha256":"e","map_sha256":"m","rom_sha256":"r","guest_log_sha256":"l"}`)
	if _, err := parseInventory(data, 128); err != nil {
		t.Fatal(err)
	}
	if _, err := parseInventory(data, 256); err == nil {
		t.Fatal("accepted inventory from a different context")
	}
}
