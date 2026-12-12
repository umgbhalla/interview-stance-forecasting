# Ben Affleck · Terminal occasion mapping

The #5390 metadata release covers the ten paired sources in the 31-source
coverage ledger. Three belong to W_A and seven to W_B. Each paired source
maps to a distinct registered appearance. No unpaired episode receives
a feature row. The process uses neither transcript text nor model outcomes.

Run `uv run --offline --locked python scripts/terminal-occasion.py MANIFEST REGISTRY`
from the repository root with the #5359 pairing manifest and freeze-01 registry.
The script checks both hashes before processing. Public source links are in
[the coding table](../configs/terminal-occasions.csv) and
[the release table](../configs/terminal-releases.csv). The frozen TRAIN
function `build_context` checks release and trigger dates. The registered
appearance date can be a publication date.

| File under runs/terminal-occasion | SHA256 |
|---|---|
| occasion-sealed.parquet | `71d25e5a8f93b944eb11d505476433c64d1722e604b814b0e4fb9abd905dbcf1` |
| occasion-sealed-episodes.parquet | `5304001e4b596ec8c2c038e43e777ab458f16b8e05f6e42e2d4c54ab96e266c3` |

Check the episode ID against appearance ID and date in the second file.
Join the first file on appearance ID and date. P3 uses only the primary
occasion from this table. The medium and assumed host prior preserve the
TRAIN interface. Initiator and secondary tags are metadata judgments.

Seven bookings promote a film within the registered release window.
The GQ career survey is a retrospective with a secondary tour tag.
The VP Land feature concerns the InterPositive acquisition announced
one day earlier. Bloomberg Screentime lists Ben Affleck as a speaker
and Artists Equity CEO. The listing alone does not establish a film
booking, so the primary occasion remains other_unknown. No alternate
coding is selected from scores.
