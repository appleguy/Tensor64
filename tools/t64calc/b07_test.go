package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"reflect"
	"testing"
)

func TestB07EmissionMatchesSavedFixtures(t *testing.T) {
	for _, context := range []int64{128, 256} {
		t.Run(fmt.Sprint(context), func(t *testing.T) {
			path := fmt.Sprintf("../../codesign/layout_v2_fixtures/good_b07_ctx%d_v1.json", context)
			want, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			var out, stderr bytes.Buffer
			if code := runEmitB07([]string{"--context", fmt.Sprint(context), "--fixture"}, &out, &stderr); code != 0 {
				t.Fatalf("emit: %d %s", code, stderr.String())
			}
			if !bytes.Equal(want, out.Bytes()) {
				t.Fatal("saved fixture differs from emit-b07 --fixture")
			}
			l, err := EmitB07(context)
			if err != nil {
				t.Fatal(err)
			}
			if !CheckLayoutV1(l).Valid {
				t.Fatal("emitted layout rejected")
			}
			data, _ := json.Marshal(l)
			if err := validateV2Schema(data); err != nil {
				t.Fatalf("v1 schema branch: %v", err)
			}
			peak := int64(5351168)
			if context == 256 {
				peak = 5699328
			}
			if l.RDRAM.ExtentBytes != peak {
				t.Fatalf("peak=%d want=%d", l.RDRAM.ExtentBytes, peak)
			}
			if l.DeploymentFit || l.DataStatus != "UNCLEAN" || l.EvidenceClass != "HOST_SYNTHETIC" || len(l.UncleanResiduals) == 0 {
				t.Fatal("emitter upgraded evidence")
			}
		})
	}
}

func TestB07PreservesLegacyInventoryAndRejectsOmission(t *testing.T) {
	data, err := os.ReadFile("testdata/b07_ctx256_without_outputs.json")
	if err != nil {
		t.Fatal(err)
	}
	var f struct {
		Layout DeploymentLayoutV1 `json:"layout"`
	}
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatal(err)
	}
	if report := CheckLayoutV1(f.Layout); report.Valid || !issueCodes(report)["output_region_missing"] {
		t.Fatal("original incomplete layout did not fail output inventory")
	}
	l, err := EmitB07(256)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(l.ROM, f.Layout.ROM) || !reflect.DeepEqual(l.DMA, f.Layout.DMA) || !reflect.DeepEqual(l.Model, f.Layout.Model) || !reflect.DeepEqual(l.KVCache, f.Layout.KVCache) {
		t.Fatal("ROM/DMA/model/KV changed while adding outputs")
	}
	if !reflect.DeepEqual(l.RDRAM.Regions[:len(f.Layout.RDRAM.Regions)], f.Layout.RDRAM.Regions) {
		t.Fatal("legacy region inventory changed")
	}
	if delta := l.RDRAM.ExtentBytes - f.Layout.RDRAM.ExtentBytes; delta != 197760 {
		t.Fatalf("output reservation delta=%d", delta)
	}
	if _, err := EmitB07(512); err == nil {
		t.Fatal("unsupported B07 context accepted")
	}
}
