// Reuse the successful local core link recipe with literal argv, no shell eval.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

func main() {
	if len(os.Args) != 4 {
		fmt.Fprintln(os.Stderr, "usage: compile_ares RECIPE_JSON SOURCE_CPP OUTPUT")
		os.Exit(2)
	}
	b, e := os.ReadFile(os.Args[1])
	if e != nil {
		panic(e)
	}
	var recipe struct {
		Argv []string
		Cwd  string
	}
	if e = json.Unmarshal(b, &recipe); e != nil {
		panic(e)
	}
	if len(recipe.Argv) < 3 || recipe.Argv[0] != "clang++" || recipe.Cwd == "" {
		panic("unexpected compiler recipe")
	}
	argv := append([]string(nil), recipe.Argv...)
	sources, outputs := 0, 0
	for i, a := range argv {
		if strings.HasSuffix(a, ".cpp") {
			argv[i] = os.Args[2]
			sources++
		}
		if a == "-mcpu=native" {
			argv[i] = "-mcpu=apple-m2"
		}
		if i > 0 && argv[i-1] == "-o" {
			argv[i] = os.Args[3]
			outputs++
		}
	}
	if sources != 1 || outputs != 1 {
		panic("unexpected source/output count")
	}
	proof, _ := json.MarshalIndent(map[string]any{"argv": argv, "cwd": recipe.Cwd, "host": "Apple M2 Ultra / arm64", "gpu": false, "reused_core_archives": true}, "", "  ")
	if e = os.WriteFile(filepath.Join(filepath.Dir(os.Args[3]), "ares-compile.json"), proof, 0644); e != nil {
		panic(e)
	}
	cmd := exec.Command(argv[0], argv[1:]...)
	cmd.Dir = recipe.Cwd
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if e = cmd.Run(); e != nil {
		fmt.Fprintln(os.Stderr, e)
		os.Exit(1)
	}
}
