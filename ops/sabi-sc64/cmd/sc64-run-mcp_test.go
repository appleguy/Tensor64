package main

import (
	"strings"
	"testing"
)

func TestBuildABBAArgs_Lever3(t *testing.T) {
	repoRoot := "/Volumes/NVM/AI_Coding_Projects/Tensor64"
	args, summaryPath, err := BuildABBAArgs(repoRoot, "lever3", "/Volumes/NVM/Tensor64-Private/working/test-lever3", "", "")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	expectedScript := repoRoot + "/codesign/binding_chain_750/lever3/run_abba_physical.py"
	if len(args) == 0 || args[0] != expectedScript {
		t.Errorf("expected script %s, got %v", expectedScript, args)
	}
	if summaryPath != "/Volumes/NVM/Tensor64-Private/working/test-lever3/ABBA_SUMMARY.json" {
		t.Errorf("expected summary %s, got %s", "/Volumes/NVM/Tensor64-Private/working/test-lever3/ABBA_SUMMARY.json", summaryPath)
	}
	hasExecute := false
	hasOutputRoot := false
	for i, a := range args {
		if a == "--execute" {
			hasExecute = true
		}
		if a == "--output-root" && i+1 < len(args) && args[i+1] == "/Volumes/NVM/Tensor64-Private/working/test-lever3" {
			hasOutputRoot = true
		}
	}
	if !hasExecute {
		t.Errorf("missing --execute flag: %v", args)
	}
	if !hasOutputRoot {
		t.Errorf("missing --output-root flag: %v", args)
	}
}

func TestBuildABBAArgs_Lever6(t *testing.T) {
	repoRoot := "/Volumes/NVM/AI_Coding_Projects/Tensor64"
	args, summaryPath, err := BuildABBAArgs(repoRoot, "6", "", "", "")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	expectedScript := repoRoot + "/codesign/binding_chain_750/lever6/run_abba_physical.py"
	if len(args) == 0 || args[0] != expectedScript {
		t.Errorf("expected script %s, got %v", expectedScript, args)
	}
	if !strings.HasSuffix(summaryPath, "/ABBA_SUMMARY.json") {
		t.Errorf("expected summary ending in ABBA_SUMMARY.json, got %s", summaryPath)
	}
	hasExecute := false
	for _, a := range args {
		if a == "--execute" {
			hasExecute = true
		}
	}
	if !hasExecute {
		t.Errorf("missing --execute flag: %v", args)
	}
}

func TestBuildABBAArgs_EmptyLever(t *testing.T) {
	_, _, err := BuildABBAArgs("/tmp", "", "", "", "")
	if err == nil {
		t.Errorf("expected error on empty lever, got nil")
	}
}

func TestBuildABBAArgs_Lever5(t *testing.T) {
	repoRoot := "/Volumes/NVM/AI_Coding_Projects/Tensor64"
	args, _, err := BuildABBAArgs(repoRoot, "lever5", "", "/tmp/buildA", "/tmp/buildB")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	hasBuildA := false
	hasBuildB := false
	for i, a := range args {
		if a == "--build-a" && i+1 < len(args) && args[i+1] == "/tmp/buildA" {
			hasBuildA = true
		}
		if a == "--build-b" && i+1 < len(args) && args[i+1] == "/tmp/buildB" {
			hasBuildB = true
		}
	}
	if !hasBuildA || !hasBuildB {
		t.Errorf("lever5 missing build-a or build-b flags: %v", args)
	}
}
