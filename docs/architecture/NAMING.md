# Naming and compatibility

Use descriptive English names for new modules, functions, classes, tests and documentation. Follow Python conventions: snake_case for modules and functions, PascalCase for classes, uppercase for constants. Prefer names that describe responsibility, such as `routing`, `store`, `causal_audit` and `paired_statistics`.

| Existing identifier | Meaning or role |
| --- | --- |
| core | Local computation, associative memory and structured recurrence |
| kia | Established implementation identifier for selective exact-record memory access |
| mreh | Relational energy refinement mechanism |
| model | Integrated reference and stage execution |
| experiments | Registered research infrastructure |

Preserve scientific acronyms, mathematical symbols and registered identifiers where they carry meaning. Legacy milestone, work-package and experiment-card identifiers are appropriate for exact historical references, not default names for new features.

Do not rename existing public imports, checkpoint parameter keys, serialized fields, test node IDs or frozen report paths solely for appearance. Any migration must document compatibility, update consumers and verify historical reproduction before removal of old paths. Do not introduce empty alias packages merely to make the directory tree look different.

See the [software architecture](README.md) and [contribution guide](../../CONTRIBUTING.md).
