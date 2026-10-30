package runnerweb

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const validSeatBrowserJSON = `{"app_path":"/Users/scott/openrig-m2-web/browser/Google Chrome Beta.app","app_name":"Google Chrome Beta","bundle_id":"com.google.Chrome.beta","user_data_dir":"/Users/scott/openrig-m2-web/browser/profile"}`

func withSeatBrowser(t *testing.T, b *seatBrowser, err error) {
	t.Helper()
	previous := loadSeatBrowser
	loadSeatBrowser = func() (*seatBrowser, error) { return b, err }
	t.Cleanup(func() { loadSeatBrowser = previous })
}

func TestSeatBrowserPromptNamesTheDedicatedAppAndKeepsThePersonsChromeOut(t *testing.T) {
	b, err := parseSeatBrowser([]byte(validSeatBrowserJSON))
	if err != nil {
		t.Fatal(err)
	}
	withSeatBrowser(t, b, nil)
	prompt, _, err := buildManagedSeatPrompt("Pro task", "rank the options", "GPT-6", "Pro", "", "qitem-test", 1, 1, "", "")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"Use Computer Use only in the dedicated browser application Google Chrome Beta (/Users/scott/openrig-m2-web/browser/Google Chrome Beta.app)",
		"Never address or switch to /Applications/Google Chrome.app, Safari or any other browser or application",
		"Address this application only by its bundle identifier com.google.Chrome.beta in every Computer Use call (for example cua.getApp(\"com.google.Chrome.beta\"))",
		"never by the display name \"Google Chrome\"",
		"Nobody should be using Google Chrome Beta",
		"do not launch, sign in to, or fall back to any other browser",
		"The user changed '/Users/scott/openrig-m2-web/browser/Google Chrome Beta.app'",
		"with Google Chrome Beta frontmost press `cmd+t`",
		"Make at most two such recoveries in total",
	} {
		if !strings.Contains(prompt, want) {
			t.Fatalf("dedicated-browser prompt is missing %q", want)
		}
	}
	for _, banned := range []string{
		"A person also uses this Chrome",
		"The user changed '/Applications/Google Chrome.app'",
		"with Chrome frontmost",
	} {
		if strings.Contains(prompt, banned) {
			t.Fatalf("dedicated-browser prompt still carries the shared-Chrome wording %q", banned)
		}
	}
}

func TestSeatBrowserAbsentKeepsTheSharedChromePrompt(t *testing.T) {
	withSeatBrowser(t, nil, nil)
	prompt, _, err := buildManagedSeatPrompt("Pro task", "rank the options", "GPT-6", "Pro", "", "qitem-test", 1, 1, "", "")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"Use Computer Use in Chrome on chatgpt.com only",
		"A person also uses this Chrome",
		"with Chrome frontmost press `cmd+t`",
	} {
		if !strings.Contains(prompt, want) {
			t.Fatalf("shared-Chrome prompt is missing %q", want)
		}
	}
}

func TestSeatBrowserLoadErrorFailsClosedBeforeAnyPrompt(t *testing.T) {
	withSeatBrowser(t, nil, os.ErrInvalid)
	if prompt, _, err := buildManagedSeatPrompt("Pro task", "rank the options", "GPT-6", "Pro", "", "qitem-test", 1, 1, "", ""); err == nil || prompt != "" {
		t.Fatalf("a broken seat browser file must stop the prompt, not fall back to the shared Chrome: %q, %v", prompt, err)
	}
}

func TestParseSeatBrowserRejectsTheSharedChromeAndUnsafeValues(t *testing.T) {
	for name, body := range map[string]string{
		"shared app path":     `{"app_path":"/Applications/Google Chrome.app","app_name":"Google Chrome","bundle_id":"com.google.Chrome.beta"}`,
		"shared bundle id":    `{"app_path":"/Users/scott/x/Chrome Beta.app","app_name":"Chrome Beta","bundle_id":"com.google.Chrome"}`,
		"relative app path":   `{"app_path":"browser/Chrome Beta.app","app_name":"Chrome Beta","bundle_id":"com.google.Chrome.beta"}`,
		"not an app":          `{"app_path":"/Users/scott/x/chrome","app_name":"Chrome Beta","bundle_id":"com.google.Chrome.beta"}`,
		"quote in the name":   `{"app_path":"/Users/scott/x/Chrome Beta.app","app_name":"Chrome \"Beta\"","bundle_id":"com.google.Chrome.beta"}`,
		"newline in the path": `{"app_path":"/Users/scott/x\n/Chrome Beta.app","app_name":"Chrome Beta","bundle_id":"com.google.Chrome.beta"}`,
		"missing name":        `{"app_path":"/Users/scott/x/Chrome Beta.app","bundle_id":"com.google.Chrome.beta"}`,
		"missing bundle id":   `{"app_path":"/Users/scott/x/Chrome Beta.app","app_name":"Chrome Beta"}`,
		"unknown field":       `{"app_path":"/Users/scott/x/Chrome Beta.app","app_name":"Chrome Beta","bundle_id":"com.google.Chrome.beta","extra":1}`,
		"shared profile":      `{"app_path":"/Users/scott/x/Chrome Beta.app","app_name":"Chrome Beta","bundle_id":"com.google.Chrome.beta","user_data_dir":"/Users/scott/Library/Application Support/Google/Chrome"}`,
		"relative profile":    `{"app_path":"/Users/scott/x/Chrome Beta.app","app_name":"Chrome Beta","bundle_id":"com.google.Chrome.beta","user_data_dir":"profile"}`,
		"not json":            `not json`,
	} {
		if b, err := parseSeatBrowser([]byte(body)); err == nil {
			t.Fatalf("%s: expected rejection, got %+v", name, b)
		}
	}
}

func TestDefaultLoadSeatBrowserReadsTheExplicitFileAndFailsWhenItIsMissing(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "seat-browser.json")
	if err := os.WriteFile(path, []byte(validSeatBrowserJSON), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv(seatBrowserFileEnv, path)
	b, err := defaultLoadSeatBrowser()
	if err != nil || b == nil || b.BundleID != "com.google.Chrome.beta" {
		t.Fatalf("explicit seat browser file was not loaded: %+v, %v", b, err)
	}
	t.Setenv(seatBrowserFileEnv, filepath.Join(dir, "missing.json"))
	if b, err := defaultLoadSeatBrowser(); err == nil {
		t.Fatalf("an explicit but missing seat browser file must fail, got %+v", b)
	}
}
