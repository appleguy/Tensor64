package runnerweb

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

// seatBrowserFileEnv names an explicit seat-browser file. Without it the
// backend looks for seat-browser.json beside its bin directory.
const seatBrowserFileEnv = "OPENRIG_WEB_SEAT_BROWSER_FILE"

// seatBrowser describes a browser application reserved for the managed seat,
// so that Computer Use never touches the browser a person is using. When no
// file is present the seat keeps using the shared Chrome and the prompt says
// that a person may also be using it.
type seatBrowser struct {
	AppPath     string `json:"app_path"`
	AppName     string `json:"app_name"`
	BundleID    string `json:"bundle_id"`
	UserDataDir string `json:"user_data_dir"`
}

// loadSeatBrowser is replaced in tests.
var loadSeatBrowser = defaultLoadSeatBrowser

var seatBrowserText = regexp.MustCompile(`^[A-Za-z0-9 ._+()/-]+$`)

func defaultLoadSeatBrowser() (*seatBrowser, error) {
	path := strings.TrimSpace(os.Getenv(seatBrowserFileEnv))
	explicit := path != ""
	if !explicit {
		exe, err := os.Executable()
		if err != nil {
			return nil, nil
		}
		path = filepath.Join(filepath.Dir(exe), "..", "seat-browser.json")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) && !explicit {
			return nil, nil
		}
		return nil, fmt.Errorf("read seat browser file %s: %w", path, err)
	}
	return parseSeatBrowser(data)
}

// parseSeatBrowser fails closed: a malformed or unsafe file must never fall
// back to the shared Chrome, because that is the browser a person is using.
func parseSeatBrowser(data []byte) (*seatBrowser, error) {
	var b seatBrowser
	decoder := json.NewDecoder(strings.NewReader(string(data)))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&b); err != nil {
		return nil, fmt.Errorf("seat browser file is not valid: %w", err)
	}
	b.AppPath = strings.TrimSpace(b.AppPath)
	b.AppName = strings.TrimSpace(b.AppName)
	b.BundleID = strings.TrimSpace(b.BundleID)
	b.UserDataDir = strings.TrimSpace(b.UserDataDir)
	if !filepath.IsAbs(b.AppPath) || !strings.HasSuffix(b.AppPath, ".app") || !seatBrowserText.MatchString(b.AppPath) {
		return nil, errors.New("seat browser app_path must be an absolute .app path of plain characters")
	}
	if b.AppName == "" || !seatBrowserText.MatchString(b.AppName) {
		return nil, errors.New("seat browser app_name is required and must be plain characters")
	}
	if b.BundleID == "" || !seatBrowserText.MatchString(b.BundleID) {
		return nil, errors.New("seat browser bundle_id is required and must be plain characters")
	}
	if strings.EqualFold(filepath.Clean(b.AppPath), "/Applications/Google Chrome.app") || strings.EqualFold(b.BundleID, "com.google.Chrome") {
		return nil, errors.New("seat browser must not be the shared Google Chrome application")
	}
	if b.UserDataDir != "" {
		if !filepath.IsAbs(b.UserDataDir) || !seatBrowserText.MatchString(b.UserDataDir) {
			return nil, errors.New("seat browser user_data_dir must be an absolute path of plain characters")
		}
		if strings.HasSuffix(filepath.Clean(b.UserDataDir), "Library/Application Support/Google/Chrome") {
			return nil, errors.New("seat browser user_data_dir must not be the shared Chrome profile directory")
		}
	}
	return &b, nil
}
