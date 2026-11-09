package factory

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestReviewerPoolCancellationAndStop(t *testing.T) {
	pool := t.TempDir()
	_, release1, err := acquireReviewer(t.Context(), pool, "")
	if err != nil {
		t.Fatal(err)
	}
	defer release1()
	_, release2, err := acquireReviewer(t.Context(), pool, "")
	if err != nil {
		t.Fatal(err)
	}
	defer release2()
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()
	if _, _, err := acquireReviewer(ctx, pool, ""); err != context.DeadlineExceeded {
		t.Fatalf("got %v", err)
	}
	stop := filepath.Join(pool, "stop")
	if err := os.WriteFile(stop, []byte("stop"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, _, err := acquireReviewer(t.Context(), pool, stop); err == nil {
		t.Fatal("stop ignored")
	}
}

func TestUnitIntentSupportsMayaOnlyOnSabiRoute(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "intent.json")
	b, _ := json.Marshal(CallReceipt{Role: "critic", Model: "local/deepseek-v4.1-flash-maya-s-4090", Route: "local/deepseek-maya-s"})
	if err := os.WriteFile(path, b, 0600); err != nil {
		t.Fatal(err)
	}
	sabi, _ := NewRouteBinding("local/w680-sabi-noema", "local/glm-5.3-flash")
	if ok, err := unitHasSelectedRouteIntents(root, sabi); err != nil || !ok {
		t.Fatalf("sabi %v %v", ok, err)
	}
	deepseek, _ := NewRouteBinding("local/deepseek-v4.1-flash", "local/glm-5.3-flash")
	if ok, err := unitHasSelectedRouteIntents(root, deepseek); err != nil || ok {
		t.Fatalf("deepseek %v %v", ok, err)
	}
}
