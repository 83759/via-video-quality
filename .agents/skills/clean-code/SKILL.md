---
name: clean-code
description: Apply this repository's formatting and readability conventions when writing, editing, or reviewing Python and shell code.
---

# Clean code

Follow these conventions when adding or editing code in this repository. Use
`src/main.py` as the reference for spacing and readable Python layout.

## Readability

- Write straightforward code with descriptive names and explicit steps.
- Separate logical stages with a single blank line. Configuration loading,
  validation, path resolution, and execution should be easy to distinguish.
- Keep related statements together. Avoid both dense blocks and a blank line
  after every statement.
- Use early validation and clear errors to keep the main execution path readable.
- Keep functions focused. Extract a helper when it gives a coherent operation a
  useful name or removes duplication.
- Add abstractions, classes, dependencies, and configuration layers only when the
  requested behavior needs them.
- Write comments that explain intent or a constraint. Avoid comments that repeat
  the code.

## Python formatting

- Follow PEP 8 and any formatter configuration already present in the repository.
- Use four spaces for indentation and two blank lines between top-level functions
  and classes.
- Group imports into standard library, third-party, and project imports, with a
  blank line between groups.
- When an argument list spans multiple lines, put each argument on its own line,
  include a trailing comma, and put the closing parenthesis on its own line.
- Use descriptive `snake_case` names and clear parameter and return annotations
  for new functions.
- Prefer ordinary statements over nested expressions, inline conditionals, and
  comprehensions with several transformations or conditions.
- Use multiline control flow. Avoid semicolon-separated statements and inline
  `if`, `try`, or loop bodies.

For example, format a multiline call like this.

```python
parser.add_argument(
    "--config",
    type=Path,
    default=Path("config.json"),
    help="Run configuration file (default: config.json)",
)
```

## Shell scripts

- Quote variable expansions and use arrays for commands with variable arguments.
- Use multiline conditionals and loops instead of compressing several statements
  onto one line.
- Separate parsing, validation, remote execution, and result handling with blank
  lines.

## Editing and verification

- Keep changes focused on the request and preserve existing behavior unless the
  requested change requires changing it.
- Inspect the final diff for spacing, naming, duplication, and unnecessary logic.
- Run checks appropriate to the change. For formatting-only edits, confirm that
  the code still parses and its behavior is preserved.
