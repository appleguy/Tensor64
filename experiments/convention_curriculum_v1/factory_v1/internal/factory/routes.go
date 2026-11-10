package factory

import (
	"errors"
	"fmt"
)

// These are recognized catalog identities, not live-capacity admissions. The
// model/family relationship follows the existing routeq catalog, not user input.
type ModelBinding struct {
	Model  string `json:"model"` // immutable route + model selector
	Route  string `json:"route"` // discoverable catalog route
	Family string `json:"family"`
}
type RouteBinding struct {
	Author ModelBinding `json:"author"`
	Critic ModelBinding `json:"critic"`
}

func knownModel(model string) (ModelBinding, error) {
	switch model {
	case "codex/gpt-6-luna":
		return ModelBinding{model, "codex", "gpt"}, nil
	case "codex/gpt-6.1-terra":
		return ModelBinding{model, "codex", "gpt"}, nil
	case "native-fleet/qwen@qwen3.8-27b-3090":
		return ModelBinding{model, "native-fleet/qwen", "qwen"}, nil
	case "local/deepseek-v4.1-flash":
		return ModelBinding{model, "local/deepseek", "deepseek"}, nil
	case "local/deepseek-v4.1-flash-maya-s-4090":
		return ModelBinding{model, "local/deepseek-maya-s", "deepseek"}, nil
	case "local/glm-5.3-flash":
		return ModelBinding{model, "local/glm", "glm"}, nil
	case "local/w680-sabi-noema":
		return ModelBinding{model, "local/w680-sabi", "qwen"}, nil
	default:
		return ModelBinding{}, fmt.Errorf("unknown or policy-closed model %q", model)
	}
}
func NewRouteBinding(author, critic string) (RouteBinding, error) {
	a, err := knownModel(author)
	if err != nil {
		return RouteBinding{}, err
	}
	c, err := knownModel(critic)
	if err != nil {
		return RouteBinding{}, err
	}
	route := RouteBinding{a, c}
	return route, route.Validate()
}
func (r RouteBinding) Validate() error {
	a, err := knownModel(r.Author.Model)
	if err != nil {
		return err
	}
	c, err := knownModel(r.Critic.Model)
	if err != nil {
		return err
	}
	if a != r.Author || c != r.Critic {
		return errors.New("model/family binding differs from catalog")
	}
	if a.Family == c.Family && !(a.Model == "codex/gpt-6-luna" && c.Model == "codex/gpt-6.1-terra") && !r.sabiSelfReview() {
		return errors.New("same-family review prohibited except labelled Luna/Terra fallback")
	}
	if a.Route == "local/deepseek" || a.Route == "local/w680-sabi" || a.Route == "local/deepseek-maya-s" || c.Route == "local/glm" || c.Route == "local/deepseek-maya-s" {
		if !((a.Model == "local/deepseek-v4.1-flash" || a.Model == "local/w680-sabi-noema") &&
			(c.Model == "local/glm-5.3-flash" || (a.Model == "local/w680-sabi-noema" && c.Model == "local/deepseek-v4.1-flash-maya-s-4090") || r.sabiSelfReview())) {
			return errors.New("local models require a DeepSeek or Sabi author and a permitted cross-family critic")
		}
	}
	return nil
}

// Owner selector 2026-11-10 ("Sabi reviews Sabi"): with WRX DeepSeek drained
// and Mac GLM unloaded, W680 Sabi may review its own drafts after it passes
// blind calibration. It stays labelled same-family in every receipt.
func (r RouteBinding) sabiSelfReview() bool {
	return r.Author.Model == "local/w680-sabi-noema" && r.Critic.Model == "local/w680-sabi-noema"
}
func (r RouteBinding) ID() string {
	if r.sabiSelfReview() {
		return "local-sabi-author/sabi-critic-owner-approved"
	}
	if r.ReviewClass() == "same-family" {
		return "luna-terra"
	}
	if r.Author.Model == "local/deepseek-v4.1-flash" && r.Critic.Model == "local/glm-5.3-flash" {
		return "local-deepseek-author/glm-critic"
	}
	if r.Author.Model == "local/w680-sabi-noema" && r.Critic.Model == "local/glm-5.3-flash" {
		return "local-sabi-author/glm-critic"
	}
	return r.Author.Family + "-" + r.Critic.Family
}
func (r RouteBinding) ReviewClass() string {
	if r.Author.Family == r.Critic.Family {
		return "same-family"
	}
	return "cross-family"
}

// ValidatePlan is deliberately checked before a host invoker or any writes.
// A v1 plan is immutable historical evidence, not permission to run Sonnet.
func ValidatePlan(p Plan) error {
	if p.Schema != "t64-factory-plan-v2" {
		return errors.New("legacy or invalid plan schema: create a v2 plan with explicit non-Claude route")
	}
	if p.SourceStatus != "unverified_p2_train_membership" && p.SourceStatus != "p2_train_bound_unreviewed" && p.SourceStatus != "p1_eval_bound_unreviewed" {
		return errors.New("invalid source status: P2 membership has not been verified")
	}
	if err := p.RouteBinding.Validate(); err != nil {
		return fmt.Errorf("invalid plan route binding: %w", err)
	}
	if len(p.Units) == 0 {
		return errors.New("plan has no units")
	}
	ids := map[string]bool{}
	for i, u := range p.Units {
		if u.Ordinal != i || u.UnitID == "" || ids[u.UnitID] || u.Route != p.RouteBinding.ID() || u.AuthorFamily != p.RouteBinding.Author.Family || u.CriticFamily != p.RouteBinding.Critic.Family {
			return fmt.Errorf("unit %d has stale or invalid route/identity binding", i)
		}
		ids[u.UnitID] = true
	}
	return nil
}

// P2 source identity is checked against pinned receipt, full TRAIN manifest and original bytes.
func requireP2SourceAdmission(p Plan) error {
	if p.SourceStatus != "p2_train_bound_unreviewed" && p.SourceStatus != "p1_eval_bound_unreviewed" {
		return errors.New("P2 TRAIN source membership not bound; authoring held")
	}
	sources := make([]Source, 0, len(p.Units))
	for _, u := range p.Units {
		sources = append(sources, u.Source)
	}
	if p.SourceStatus == "p1_eval_bound_unreviewed" {
		return verifyP1EvalSources(sources, p1Root, p1ReceiptSHA, p1EvalSHA)
	}
	return verifyP2Sources(sources, p2Root, p2ReceiptSHA, p2TrainSHA)
}
