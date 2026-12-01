import json
from pathlib import Path
p=Path(__file__).parent
source=json.loads((p.parent/'sco228/gpu1_evaluation_sequence.json').read_text())
pins=source['runtime_pins']['remote_source_pins']
(p/'j4_expected_source_pins_v1.json').write_text(json.dumps({k:v['sha256'] for k,v in pins.items()},sort_keys=True,indent=2)+'\n')
