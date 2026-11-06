package g3layout_events

import (
	"strings"
	"testing"
)

func TestReuseAndCaptureEnd(t *testing.T) {
	log := "T64ALLOC,id=a,offset=4096,bytes=64,live=1\nT64ALLOC,id=a,offset=4096,bytes=64,live=0\nT64ALLOC,id=a,offset=4096,bytes=32,live=1\n"
	a, err := Parse(strings.NewReader(log), []Extent{{"text", 0, 1024}})
	if err != nil || len(a) != 2 || a[0].EndLine != 2 || a[1].EndLine != 0 {
		t.Fatalf("%+v %v", a, err)
	}
}

func TestRejectInvalidPlacements(t *testing.T) {
	first := "T64ALLOC,id=a,offset=4096,bytes=64,live=1\n"
	cases := []string{
		first + "T64ALLOC,id=b,offset=4128,bytes=64,live=1\n",
		first + "T64ALLOC,id=a,offset=4096,bytes=63,live=0\n",
		"T64ALLOC,id=b,offset=512,bytes=1,live=1\n",
		"T64ALLOC,id=b,offset=8388608,bytes=1,live=1\n",
		"T64ALLOC,id=b,offset=0,bytes=0,live=1\n",
		"T64ALLOC,id=b,offset=1,bytes=1,live=1,extra=x\n",
	}
	for _, log := range cases {
		if _, err := Parse(strings.NewReader(log), []Extent{{"text", 0, 1024}}); err == nil {
			t.Errorf("accepted %q", log)
		}
	}
}
