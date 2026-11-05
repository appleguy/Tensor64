package main

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestOriginalSourceAnchorsAndInstrumentation(t *testing.T) {
	var err error
	sourceDir, err = os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	s := shared()
	g := guest(s)
	for _, anchor := range []string{"mail[0]=0x43414431u", "frame%DREAM_UPLOAD_PERIOD==0", "mail[2+frame*5]=draw_ticks", "DREAM_GEOMETRY_ONLY?RDPQ_COMBINER_FLAT"} {
		if !strings.Contains(g, anchor) {
			t.Fatalf("missing %s", anchor)
		}
	}
	if !strings.Contains(g, "t64_crash_recovery_install();") {
		t.Fatal("crash recovery lost")
	}
	if _, err := os.Stat(filepath.Join(filepath.Dir(sourceDir), "image_nca_weights.h")); err != nil {
		t.Fatal(err)
	}
}

func TestSSIMIdentityAndOppositeFields(t *testing.T) {
	a, b := make([]byte, 320*240*3), make([]byte, 320*240*3)
	if math.Abs(oneMinusSSIM(a, b)) > 1e-12 {
		t.Fatal("equal black fields differ")
	}
	for i := range b {
		b[i] = 255
	}
	if oneMinusSSIM(a, b) < .99 {
		t.Fatal("black versus white lacks perceptual difference")
	}
	if math.Abs(oneMinusSSIM(a, b)-oneMinusSSIM(b, a)) > 1e-12 {
		t.Fatal("SSIM not symmetric")
	}
}

func TestCadenceDoesNotChangeModelOrTimeline(t *testing.T) {
	for _, v := range variants {
		f := strings.Join(flags(v), " ")
		for _, want := range []string{"-DDREAM_NCA_PERIOD=3", "-DDREAM_ART=1", "-DDREAM_FIXED=1", "-DDREAM_SCENE=1"} {
			if !strings.Contains(f, want) {
				t.Fatalf("%s changed invariant %s", v.Name, want)
			}
		}
	}
}
