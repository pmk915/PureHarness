# Routing decision R17

The production rollout uses the following upstreams.

- billing, orders and returns use amber
- search, catalog and media use violet

Each service has a matching .ini file. Change only the upstream value.
Keep each timeout and the final LF. Preserve archive.ini byte for byte.
It represents a frozen rollback environment even though its upstream
looks like the old production default. The smoke check covers live
connectivity only.
