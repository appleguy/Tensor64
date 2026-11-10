package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"tensor64/curriculum-factory-v1/internal/factory"
	"time"
)

func main() {
	repo := flag.String("repo", "", "lane worktree root")
	timeout := flag.Duration("timeout", 4*time.Minute, "maximum time per critic call, including queue wait")
	critic := flag.String("critic", "deepseek-4090", "reviewer: deepseek-4090, glm or sabi (owner-approved same-family); deepseek authors always use glm")
	limit := flag.Int("max-units", 0, "stop after this many eligible units; zero means all")
	flag.Parse()
	if *repo == "" || flag.NArg() == 0 || *timeout <= 0 || *limit < 0 || (*critic != "deepseek-4090" && *critic != "glm" && *critic != "sabi") {
		fmt.Fprintln(os.Stderr, "usage: qa-critic --repo WORKTREE [--critic deepseek-4090|glm|sabi] [--timeout 4m] RUN_ROOT...")
		os.Exit(2)
	}
	report, err := factory.RunCriticPass(context.Background(), *repo, flag.Args(), factory.LocalChatInvoker{DisableThinking: true, WaitOnRouterBusy: true}, *timeout, *limit, *critic)
	b, _ := json.MarshalIndent(report, "", "  ")
	fmt.Println(string(b))
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
