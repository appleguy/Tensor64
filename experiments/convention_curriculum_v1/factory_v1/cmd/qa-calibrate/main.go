package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"tensor64/curriculum-factory-v1/internal/factory"
	"time"
)

func main() {
	repo := flag.String("repo", "", "Tensor64 repo root")
	input := flag.String("input", "", "blinded calibration JSON")
	out := flag.String("out", "", "private calibration output directory")
	extra := flag.String("extra", "", "additional prompt fix")
	critic := flag.String("critic", "deepseek-4090", "reviewer: deepseek-4090, glm or sabi")
	timeout := flag.Duration("timeout", 30*time.Minute, "maximum model call time")
	flag.Parse()
	if *repo == "" || *input == "" || *out == "" || *timeout <= 0 || flag.NArg() != 0 {
		fmt.Fprintln(os.Stderr, "usage: qa-calibrate --repo DIR --input BLIND.json --out PRIVATE_DIR")
		os.Exit(2)
	}
	path, err := factory.CriticCalibration(context.Background(), *repo, *input, *out, *extra, *critic, *timeout)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	fmt.Println(path)
}
