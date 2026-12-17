package main

import (
	"bytes"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

// These are byte-identical snapshots of codesign/schemas, checked by a test.
// Embedding keeps the installed CLI independent of cwd and prohibits network I/O.
//
//go:embed schemas/*.json
var layoutSchemas embed.FS

var compiledLayoutSchema = sync.OnceValues(func() (*jsonschema.Schema, error) {
	return compileLayoutSchemas("deployment_layout_v2.schema.json")
})

var compiledLayoutV3Schema = sync.OnceValues(func() (*jsonschema.Schema, error) {
	return compileLayoutSchemas("deployment_layout_v3.schema.json")
})

func compileLayoutSchemas(entry string) (*jsonschema.Schema, error) {
	c := jsonschema.NewCompiler()
	c.UseLoader(jsonschema.SchemeURLLoader{})
	files, err := layoutSchemas.ReadDir("schemas")
	if err != nil {
		return nil, err
	}
	for _, file := range files {
		data, err := layoutSchemas.ReadFile("schemas/" + file.Name())
		if err != nil {
			return nil, err
		}
		doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(data))
		if err != nil {
			return nil, err
		}
		if err := c.AddResource("https://tensor64.local/schemas/"+file.Name(), doc); err != nil {
			return nil, err
		}
	}
	return c.Compile("https://tensor64.local/schemas/" + entry)
}

func validateLayoutSchema(data []byte, compiled func() (*jsonschema.Schema, error)) error {
	schema, err := compiled()
	if err != nil {
		return fmt.Errorf("compile embedded schema: %w", err)
	}
	doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(data))
	if err != nil {
		return err
	}
	err = schema.Validate(doc)
	var validation *jsonschema.ValidationError
	if errors.As(err, &validation) {
		// Library traversal follows object map order. Report sorted leaf locations
		// and keyword types instead of that nondeterministic rendered prose.
		leaves := []string{}
		var visit func(*jsonschema.ValidationError)
		visit = func(e *jsonschema.ValidationError) {
			if len(e.Causes) == 0 {
				leaves = append(leaves, fmt.Sprintf("/%s: %T", strings.Join(e.InstanceLocation, "/"), e.ErrorKind))
				return
			}
			for _, child := range e.Causes {
				visit(child)
			}
		}
		visit(validation)
		sort.Strings(leaves)
		return fmt.Errorf("schema validation failed: %s", strings.Join(leaves, "; "))
	}
	return err
}

func validateV2Schema(data []byte) error {
	return validateLayoutSchema(data, compiledLayoutSchema)
}

func validateV3Schema(data []byte) error {
	return validateLayoutSchema(data, compiledLayoutV3Schema)
}

func layoutPayload(data []byte) ([]byte, string, error) {
	var root map[string]json.RawMessage
	if err := json.Unmarshal(data, &root); err != nil {
		return nil, "", err
	}
	// Fixture envelopes are convenience input, never deployment schema objects.
	if root["schema_version"] == nil && root["layout"] != nil {
		data = root["layout"]
		if err := json.Unmarshal(data, &root); err != nil {
			return nil, "", err
		}
	}
	var version string
	if err := json.Unmarshal(root["schema_version"], &version); err != nil {
		return nil, "", err
	}
	return data, version, nil
}
