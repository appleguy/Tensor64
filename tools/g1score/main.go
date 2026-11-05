package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 || args[0] != "verify" {
		fmt.Fprintln(stderr, "usage: g1score verify --manifest M --capture C --replay R [--tier stretch|strict] --json")
		return 2
	}

	flags := flag.NewFlagSet("verify", flag.ContinueOnError)
	flags.SetOutput(stderr)
	manifestPath := flags.String("manifest", "", "HIL run manifest JSON")
	capturePath := flags.String("capture", "", "SC64 capture directory or g1score capture JSON")
	replayPath := flags.String("replay", "", "packed CPU reference replay JSON")
	tier := flags.String("tier", "stretch", "RDRAM limit: stretch or strict")
	jsonOutput := flags.Bool("json", false, "write verdict JSON")
	if err := flags.Parse(args[1:]); err != nil {
		return 2
	}
	if flags.NArg() != 0 {
		fmt.Fprintln(stderr, "g1score: unexpected positional arguments")
		return 2
	}
	if *manifestPath == "" || *capturePath == "" || *replayPath == "" {
		fmt.Fprintln(stderr, "g1score: --manifest, --capture, and --replay are required")
		return 2
	}
	if *tier != "stretch" && *tier != "strict" {
		fmt.Fprintf(stderr, "g1score: invalid --tier %q (want stretch or strict)\n", *tier)
		return 2
	}

	manifest, err := readManifest(*manifestPath)
	if err != nil {
		return inputError(stderr, *manifestPath, err)
	}
	capture, err := readCapture(*capturePath)
	if err != nil {
		return inputError(stderr, *capturePath, err)
	}
	replay, err := readReplay(*replayPath)
	if err != nil {
		return inputError(stderr, *replayPath, err)
	}

	result := verify(manifest, capture, replay, *tier)
	if *jsonOutput {
		encoder := json.NewEncoder(stdout)
		encoder.SetEscapeHTML(false)
		encoder.SetIndent("", "  ")
		if err := encoder.Encode(result); err != nil {
			fmt.Fprintf(stderr, "g1score: encode verdict: %v\n", err)
			return 2
		}
	} else {
		fmt.Fprintf(stdout, "%s\n", result.Verdict)
		for _, reason := range result.Reasons {
			fmt.Fprintf(stdout, "%s\n", reason.Code)
		}
	}
	if result.Verdict != "PASS" {
		return 1
	}
	return 0
}

func inputError(stderr io.Writer, path string, err error) int {
	if errors.Is(err, os.ErrNotExist) {
		fmt.Fprintf(stderr, "g1score: %s: input not found\n", path)
	} else {
		fmt.Fprintf(stderr, "g1score: %s: %v\n", path, err)
	}
	return 2
}
