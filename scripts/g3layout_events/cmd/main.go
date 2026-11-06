// Command g3layout emits a source-bound projection; the checker remains the
// authority for schema and mechanical failures, never deployment certification.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"

	events ".."
)

type inventory struct {
	Schema  string `json:"schema"`
	Status  string `json:"status"`
	Context int    `json:"context_length"`
	ELF     string `json:"elf_sha256"`
	Map     string `json:"map_sha256"`
	ROM     string `json:"rom_sha256"`
	Log     string `json:"guest_log_sha256"`
	State   struct {
		Offset uint64 `json:"offset_bytes"`
		Size   uint64 `json:"size_bytes"`
	} `json:"state_symbol_inside_bss_not_additional_allocation"`
	Sections []struct {
		Name   string `json:"name"`
		Offset uint64 `json:"offset_bytes"`
		Size   uint64 `json:"size_bytes"`
	} `json:"sections"`
	Assets []struct {
		Name    string   `json:"name"`
		Bytes   uint64   `json:"bytes"`
		SHA     string   `json:"sha256"`
		Offsets []uint64 `json:"exact_rom_offsets"`
	} `json:"assets"`
}
type contract struct {
	Layout   map[string]any   `json:"layout"`
	Bindings []events.Binding `json:"bindings"`
}

func parseInventory(data []byte, context int) (inventory, error) {
	var inv inventory
	if json.Unmarshal(data, &inv) != nil || inv.Schema != "g3-linked-evidence-inventory-v1" || inv.Status != "INCOMPLETE_NOT_A_DEPLOYMENT_LAYOUT" || inv.Context != context || inv.ELF == "" || inv.Map == "" || inv.ROM == "" || inv.Log == "" {
		return inv, fmt.Errorf("invalid inventory or context mismatch")
	}
	return inv, nil
}

func run() error {
	build := flag.String("build", "", "diagnostic build directory")
	ctx := flag.Int("context", 0, "context: 128 or 256")
	logPath := flag.String("log", "", "guest log")
	mapPath := flag.String("map", "", "optional linker map override")
	contractPath := flag.String("contract", "", "source-supported v2 contract JSON")
	inspector := flag.String("inspector", "scripts/inspect_g3_linked_evidence_v1.go", "inventory source path")
	flag.Parse()
	if *build == "" || (*ctx != 128 && *ctx != 256) || *logPath == "" {
		return fmt.Errorf("-build, -context and -log required")
	}
	args := []string{"run", *inspector, "-build", *build, "-context", strconv.Itoa(*ctx), "-log", *logPath}
	if *mapPath != "" {
		args = append(args, "-map", *mapPath)
	}
	cmd := exec.Command("go", args...)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	err := cmd.Run()
	inv, parseErr := parseInventory(stdout.Bytes(), *ctx)
	if parseErr != nil {
		return fmt.Errorf("inventory failed: %v: %v: %s", parseErr, err, stderr.String())
	}
	log, err := os.ReadFile(*logPath)
	if err != nil {
		return err
	}
	if fmt.Sprintf("%x", sha256.Sum256(log)) != inv.Log {
		return fmt.Errorf("guest log changed during inspection")
	}
	var statics []events.Extent
	stateInBSS := false
	for _, s := range inv.Sections {
		statics = append(statics, events.Extent{ID: s.Name, Offset: s.Offset, Bytes: s.Size})
		if s.Name == ".bss" && inv.State.Size > 0 && inv.State.Offset >= s.Offset && inv.State.Offset-s.Offset <= s.Size && inv.State.Size <= s.Size-(inv.State.Offset-s.Offset) {
			stateInBSS = true
		}
	}
	if !stateInBSS {
		return fmt.Errorf("state symbol is not wholly inside .bss")
	}
	allocs, err := events.Parse(bytes.NewReader(log), statics)
	if err != nil {
		return err
	}
	c := contract{Layout: map[string]any{}}
	if *contractPath != "" {
		data, e := os.ReadFile(*contractPath)
		if e != nil {
			return e
		}
		if e = json.Unmarshal(data, &c); e != nil {
			return e
		}
		if c.Layout == nil {
			return fmt.Errorf("contract missing layout")
		}
	}
	var phases []string
	if ps, ok := c.Layout["phases"].([]any); ok {
		for _, p := range ps {
			v, ok := p.(string)
			if !ok {
				return fmt.Errorf("invalid phase")
			}
			phases = append(phases, v)
		}
	}
	bound, err := events.Bind(allocs, c.Bindings, phases, statics)
	if err != nil {
		return err
	}
	regions := []any{}
	if v, exists := c.Layout["regions"]; exists {
		var ok bool
		regions, ok = v.([]any)
		if !ok {
			return fmt.Errorf("contract regions must be an array")
		}
	}
	region := func(id, tier string, off, size, reserved, alignment uint64, role, source string, life map[string]any) {
		regions = append(regions, map[string]any{"id": id, "tier": tier, "offset_bytes": off, "size_bytes": size, "reserved_bytes": reserved, "alignment_bytes": alignment, "role": role, "source_ref": source, "lifetime": life})
	}
	for i, s := range inv.Sections {
		region(fmt.Sprintf("elf_section_%d", i), "rdram", s.Offset, s.Size, s.Size, 1, "linked section "+s.Name, "elf_map", map[string]any{"kind": "static"})
	}
	var unresolved []string
	for i, a := range inv.Assets {
		if len(a.Offsets) != 1 {
			unresolved = append(unresolved, a.Name)
			continue
		}
		region(fmt.Sprintf("rom_asset_%d", i), "cart_rom", a.Offsets[0], a.Bytes, a.Bytes, 1, "exact asset "+a.Name+" sha256 "+a.SHA, "rom", map[string]any{"kind": "static"})
	}
	for i, a := range bound {
		region(fmt.Sprintf("allocation_%d", i), "rdram", a.Offset, a.Bytes, a.Reserved, a.Alignment, "event "+a.ID+"; evidence: "+a.Evidence, "guest_log", map[string]any{"kind": "phases", "phases": a.Phases})
	}
	c.Layout["schema_version"] = "deployment-layout-v2"
	c.Layout["label"] = fmt.Sprintf("INCOMPLETE linked diagnostic ctx%d", *ctx)
	c.Layout["data_status"] = "UNCLEAN"
	c.Layout["unclean_residuals"] = []string{"Diagnostic data; no clean-data claim."}
	c.Layout["coverage"] = "source_bound"
	c.Layout["limitations"] = []string{"Incomplete source coverage: stack, allocator gaps, other tiers and model/output bindings require independent evidence.", "Static KV is inside BSS and is not charged again.", "Exact asset matches do not establish all ROM padding or storage coverage.", "V1 repacks linked offsets and separately allocates KV; it cannot represent this map faithfully."}
	sources := map[string]any{}
	if v, exists := c.Layout["sources"]; exists {
		var ok bool
		sources, ok = v.(map[string]any)
		if !ok {
			return fmt.Errorf("contract sources must be an object")
		}
	}
	for _, k := range []string{"elf_map", "rom", "guest_log"} {
		if _, exists := sources[k]; exists {
			return fmt.Errorf("reserved source ID %s", k)
		}
	}
	sources["elf_map"] = map[string]any{"class": "ANALYTIC", "locator": "ELF sha256 " + inv.ELF + " map sha256 " + inv.Map, "notes": "Cross-checked linked sections."}
	sources["rom"] = map[string]any{"class": "ANALYTIC", "locator": "ROM sha256 " + inv.ROM, "notes": "Unique exact asset matches only."}
	sources["guest_log"] = map[string]any{"class": "ANALYTIC", "locator": "log sha256 " + inv.Log, "notes": "Observed successful allocation events; reservation and phases separately supplied."}
	c.Layout["sources"] = sources
	c.Layout["regions"] = regions
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err = enc.Encode(c.Layout); err != nil {
		return err
	}
	return fmt.Errorf("incomplete evidence: %d allocation events, %d unmatched or ambiguous assets; checker required; output is not deployment certification", len(allocs), len(unresolved))
}
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, filepath.Base(os.Args[0])+": "+err.Error())
		os.Exit(1)
	}
}
