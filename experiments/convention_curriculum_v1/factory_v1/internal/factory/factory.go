package factory

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/appleguy/zkit/go/atomicfile"
	"github.com/appleguy/zkit/go/jsonl"
)

const (
	RouteLunaSonnet = "luna-sonnet"
	RouteSonnetLuna = "sonnet-luna"
	DraftsPerUnit   = 8
	RepairsMax      = 2
)

type Source struct {
	P1Eval              *P2Binding `json:"p1_eval,omitempty"`
	P2                  *P2Binding `json:"p2,omitempty"`
	SourceID            string     `json:"source_id"`
	SourceGroup         string     `json:"source_group"`
	FactCluster         string     `json:"fact_cluster"`
	Topic               string     `json:"topic"`
	Kind                string     `json:"kind"`
	Title               string     `json:"title"`
	Locator             string     `json:"locator"`
	Role                string     `json:"role"`
	ApprovedForTraining bool       `json:"approved_for_training"`
	FixtureOnly         bool       `json:"fixture_only"`
	Text                string     `json:"text"`
	SourceSHA256        string     `json:"source_sha256"`
	RightsClass         string     `json:"rights_class"`
	CreditState         string     `json:"credit_state"`
}

type Cell struct {
	Topic            string `json:"topic"`
	Format           string `json:"format"`
	Difficulty       int    `json:"difficulty"`
	DeficitPositions int64  `json:"deficit_positions"`
}

type Unit struct {
	UnitID            string `json:"unit_id"`
	Ordinal           int    `json:"ordinal"`
	Route             string `json:"route"`
	AuthorFamily      string `json:"author_family"`
	CriticFamily      string `json:"critic_family"`
	Source            Source `json:"source"`
	NeutralCell       Cell   `json:"neutral_cell"`
	UltraCell         Cell   `json:"ultra_cell"`
	DraftCount        int    `json:"draft_count"`
	NeutralDraftCount int    `json:"neutral_draft_count"`
	UltraDraftCount   int    `json:"ultra_draft_count"`
}

type Plan struct {
	SafetyPolicy       string       `json:"safety_policy,omitempty"`
	SourceStatus       string       `json:"source_status"`
	RouteBinding       RouteBinding `json:"route_binding"`
	Schema             string       `json:"schema"`
	RequestedUnits     int          `json:"requested_units"`
	AvailableUnits     int          `json:"available_units"`
	Ready              bool         `json:"ready"`
	SourceCount        int          `json:"source_count"`
	UniqueFactClusters int          `json:"unique_fact_clusters"`
	SkippedSources     int          `json:"skipped_sources"`
	Blockers           []string     `json:"blockers"`
	Units              []Unit       `json:"units"`
}

type familyRow struct {
	FamilyID    string   `json:"family_id"`
	CreditState string   `json:"credit_state"`
	RightsClass string   `json:"rights_class"`
	SourceIDs   []string `json:"source_ids"`
}

type registryFile struct {
	Families []familyRow `json:"families"`
}

type matrixFile struct {
	Cells []Cell `json:"cells"`
}

type loadStats struct {
	StarterRows         int `json:"starter_rows"`
	PanelRows           int `json:"panel_rows"`
	IncompletePanelRows int `json:"incomplete_panel_rows"`
	HeldOrUnapproved    int `json:"held_or_unapproved"`
	HashMismatches      int `json:"hash_mismatches"`
}

type Catalog struct {
	Sources []Source  `json:"sources"`
	Stats   loadStats `json:"stats"`
}

type Config struct {
	AuthorsPerFamily       int `json:"authors_per_family"`
	CriticsPerFamily       int `json:"critics_per_family"`
	MaxUnreviewedPerAuthor int `json:"max_unreviewed_per_author"`
	MaxRepairRounds        int `json:"max_repair_rounds"`
}

func DefaultConfig() Config {
	return Config{AuthorsPerFamily: 2, CriticsPerFamily: 1, MaxUnreviewedPerAuthor: 2, MaxRepairRounds: RepairsMax}
}

func (c Config) Validate() error {
	if c.AuthorsPerFamily < 1 || c.CriticsPerFamily < 1 || c.MaxUnreviewedPerAuthor < 1 {
		return errors.New("pacing counts must be positive")
	}
	if c.MaxRepairRounds < 0 || c.MaxRepairRounds > RepairsMax {
		return fmt.Errorf("repair rounds must be between 0 and %d", RepairsMax)
	}
	return nil
}

func LoadCatalog(registryPath, starterPath, panelPath string) (Catalog, error) {
	var reg registryFile
	if err := readJSON(registryPath, &reg); err != nil {
		return Catalog{}, fmt.Errorf("read source family registry: %w", err)
	}
	familyBySource := map[string]familyRow{}
	for _, f := range reg.Families {
		for _, id := range f.SourceIDs {
			familyBySource[id] = f
		}
	}

	catalog := Catalog{}
	seen := map[string]bool{}
	consume := func(path string, panel bool) error {
		if path == "" {
			return nil
		}
		return jsonl.EachFile(path, func(_ int, line []byte) error {
			var raw map[string]json.RawMessage
			if err := json.Unmarshal(line, &raw); err != nil {
				return err
			}
			var s Source
			if err := json.Unmarshal(line, &s); err != nil {
				return err
			}
			if panel {
				catalog.Stats.PanelRows++
			} else {
				catalog.Stats.StarterRows++
			}
			f, ok := familyBySource[s.SourceID]
			if !ok {
				catalog.Stats.HeldOrUnapproved++
				return nil
			}
			s.CreditState = f.CreditState
			if s.RightsClass == "" {
				s.RightsClass = f.RightsClass
			}
			if s.Text == "" || s.SourceSHA256 == "" || s.Topic == "" || s.Kind == "" {
				catalog.Stats.IncompletePanelRows++
				return nil
			}
			sum := sha256.Sum256([]byte(s.Text))
			if hex.EncodeToString(sum[:]) != s.SourceSHA256 {
				catalog.Stats.HashMismatches++
				return nil
			}
			if s.Role != "train" || !s.ApprovedForTraining || s.FixtureOnly || s.CreditState != "credited" {
				catalog.Stats.HeldOrUnapproved++
				return nil
			}
			if s.RightsClass == "" || s.SourceID == "" || s.SourceGroup == "" || s.FactCluster == "" {
				return errors.New("eligible source is missing rights or family metadata")
			}
			if seen[s.SourceID] {
				return nil
			}
			seen[s.SourceID] = true
			catalog.Sources = append(catalog.Sources, s)
			return nil
		})
	}
	if err := consume(starterPath, false); err != nil {
		return Catalog{}, fmt.Errorf("read starter source rows: %w", err)
	}
	if err := consume(panelPath, true); err != nil {
		return Catalog{}, fmt.Errorf("read reviewed source panel: %w", err)
	}
	sort.Slice(catalog.Sources, func(i, j int) bool { return catalog.Sources[i].SourceID < catalog.Sources[j].SourceID })
	return catalog, nil
}

func BuildPlan(requested int, catalog Catalog, matrixPath string, route RouteBinding) (Plan, error) {
	if err := route.Validate(); err != nil {
		return Plan{}, err
	}
	if requested < 1 {
		return Plan{}, errors.New("requested unit count must be positive")
	}
	var matrix matrixFile
	if err := readJSON(matrixPath, &matrix); err != nil {
		return Plan{}, fmt.Errorf("read deficit matrix: %w", err)
	}
	byTopicFormat := map[string][]Cell{}
	for _, c := range matrix.Cells {
		key := c.Topic + "\x00" + c.Format
		byTopicFormat[key] = append(byTopicFormat[key], c)
	}
	for key := range byTopicFormat {
		sort.Slice(byTopicFormat[key], func(i, j int) bool {
			a, b := byTopicFormat[key][i], byTopicFormat[key][j]
			if a.DeficitPositions != b.DeficitPositions {
				return a.DeficitPositions > b.DeficitPositions
			}
			return a.Difficulty < b.Difficulty
		})
	}

	plan := Plan{SafetyPolicy: "child-safe-skip-v1", Schema: "t64-factory-plan-v2", SourceStatus: "unverified_p2_train_membership", RouteBinding: route, RequestedUnits: requested, SourceCount: len(catalog.Sources), SkippedSources: catalog.Stats.HeldOrUnapproved + catalog.Stats.IncompletePanelRows + catalog.Stats.HashMismatches}
	type candidate struct {
		source  Source
		neutral Cell
		ultra   Cell
		score   int64
	}
	candidates := []candidate{}
	seenClusters := map[string]bool{}
	for _, s := range catalog.Sources {
		if seenClusters[s.FactCluster] {
			continue
		}
		neutral := topCell(byTopicFormat[s.Topic+"\x00grounded_dialogue"])
		ultra := topCell(byTopicFormat[s.Topic+"\x00persona_dialogue"])
		// The frozen matrix has no conversation/persona cell: allocate its
		// Ultra rewrite to the existing persona deficit, never invent a cell.
		if ultra == nil && (s.P2 != nil || s.P1Eval != nil) {
			ultra = topCell(byTopicFormat["ultra_persona\x00persona_dialogue"])
		}
		if neutral == nil || ultra == nil {
			continue
		}
		seenClusters[s.FactCluster] = true
		score := neutral.DeficitPositions
		if ultra.DeficitPositions > score {
			score = ultra.DeficitPositions
		}
		candidates = append(candidates, candidate{source: s, neutral: *neutral, ultra: *ultra, score: score})
	}
	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].score != candidates[j].score {
			return candidates[i].score > candidates[j].score
		}
		if candidates[i].neutral.DeficitPositions != candidates[j].neutral.DeficitPositions {
			return candidates[i].neutral.DeficitPositions > candidates[j].neutral.DeficitPositions
		}
		return candidates[i].source.SourceID < candidates[j].source.SourceID
	})
	plan.UniqueFactClusters = len(candidates)
	for ordinal, c := range candidates {
		if ordinal >= requested {
			break
		}
		plan.Units = append(plan.Units, Unit{
			UnitID: c.source.SourceID, Ordinal: ordinal, Route: route.ID(), AuthorFamily: route.Author.Family, CriticFamily: route.Critic.Family,
			Source: c.source, NeutralCell: c.neutral, UltraCell: c.ultra, DraftCount: DraftsPerUnit,
			NeutralDraftCount: DraftsPerUnit / 2, UltraDraftCount: DraftsPerUnit / 2,
		})
	}
	plan.AvailableUnits = plan.UniqueFactClusters
	plan.Ready = plan.AvailableUnits >= requested && len(plan.Units) == requested
	if !plan.Ready {
		plan.Blockers = append(plan.Blockers, fmt.Sprintf("requested %d distinct source-bound concept units; only %d credited train fact clusters have both grounded_dialogue and persona_dialogue deficit cells", requested, plan.AvailableUnits))
	}
	return plan, nil
}

func topCell(cells []Cell) *Cell {
	if len(cells) == 0 {
		return nil
	}
	c := cells[0]
	return &c
}

type Cursor struct {
	Schema         string   `json:"schema"`
	Lane           string   `json:"lane"`
	PlanSHA256     string   `json:"plan_sha256"`
	CompletedUnits []string `json:"completed_units"`
	CurrentUnit    string   `json:"current_unit,omitempty"`
	Stage          string   `json:"stage,omitempty"`
	RepairRounds   int      `json:"repair_rounds"`
	ApprovalSHA256 string   `json:"approval_sha256,omitempty"`
	AdmittedRows   int      `json:"admitted_rows"`
}

func NewCursor(lane, planSHA string) (Cursor, error) {
	if lane != RouteLunaSonnet && lane != RouteSonnetLuna && lane != "gpt-qwen" && lane != "qwen-gpt" && lane != "luna-terra" && lane != "local-deepseek-author/glm-critic" && lane != "local-sabi-author/glm-critic" && lane != "local-sabi-author/sabi-critic-owner-approved" {
		return Cursor{}, fmt.Errorf("invalid lane %q", lane)
	}
	if len(planSHA) != 64 {
		return Cursor{}, errors.New("plan SHA-256 must be 64 hexadecimal characters")
	}
	if _, err := hex.DecodeString(planSHA); err != nil {
		return Cursor{}, errors.New("plan SHA-256 is malformed")
	}
	return Cursor{Schema: "t64-factory-cursor-v1", Lane: lane, PlanSHA256: planSHA, CompletedUnits: []string{}}, nil
}

func SaveCursor(path string, c Cursor) error {
	data, err := json.MarshalIndent(c, "", "  ")
	if err != nil {
		return err
	}
	return atomicfile.Write(path, append(data, '\n'), 0o600)
}

func LoadCursor(path, lane, planSHA string) (Cursor, error) {
	var c Cursor
	if err := readJSON(path, &c); err != nil {
		return Cursor{}, err
	}
	if c.Schema != "t64-factory-cursor-v1" || c.Lane != lane || c.PlanSHA256 != planSHA {
		return Cursor{}, errors.New("cursor schema, lane, or plan hash differs; refusing unsafe resume")
	}
	return c, nil
}

func BeginRepair(c *Cursor) error {
	if c == nil {
		return errors.New("nil cursor")
	}
	if c.RepairRounds >= RepairsMax {
		return fmt.Errorf("repair limit %d reached", RepairsMax)
	}
	c.RepairRounds++
	c.ApprovalSHA256 = ""
	c.Stage = "repair"
	return nil
}

type PacerState struct {
	ShedLanes []string `json:"shed_lanes"`
	Stop      bool     `json:"stop"`
}

func MayStartNext(pacerPath, lane string) (bool, error) {
	if pacerPath == "" {
		return true, nil
	}
	data, err := os.ReadFile(pacerPath)
	if errors.Is(err, os.ErrNotExist) {
		return true, nil
	}
	if err != nil {
		return false, err
	}
	var state PacerState
	if err := json.Unmarshal(data, &state); err != nil {
		return false, fmt.Errorf("invalid burst pacer state: %w", err)
	}
	if state.Stop {
		return false, nil
	}
	for _, shed := range state.ShedLanes {
		if strings.EqualFold(shed, lane) {
			return false, nil
		}
	}
	return true, nil
}

func RequirePrivateOutput(path string) error {
	clean := filepath.Clean(path)
	const privateRoot = "/Volumes/NVM/Tensor64-Private/working/"
	if !strings.HasPrefix(clean, privateRoot) {
		return fmt.Errorf("generated content must be written under %s", privateRoot)
	}
	return nil
}

func readJSON(path string, out any) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(data, out); err != nil {
		return fmt.Errorf("decode %s: %w", path, err)
	}
	return nil
}
