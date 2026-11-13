---
name: clean-code
description: Apply this repository's readability and formatting principles when writing, editing, or reviewing code in any programming language.
---

# Clean code

Apply these principles to code in every language used in this repository.
Follow the language's idioms and the project's existing conventions. Python and
shell below illustrate how to apply the shared principles.

## Readability

- Write straightforward code with descriptive names and explicit steps.
- Separate logical stages with blank lines so that each step is easy to follow.
- Keep related statements together. Avoid both dense blocks and a blank line
  after every statement.
- Use early validation and clear errors to keep the main execution path readable.
- Keep functions focused. Extract a helper when it gives a coherent operation a
  useful name or removes duplication.
- Follow the language's naming conventions and use type information where it
  clarifies interfaces and follows existing project conventions.
- Prefer readable control flow and expressions. Expand code when nested
  expressions, compressed statements, or several operations hide its intent.
- Add abstractions, classes, dependencies, and configuration layers only when the
  requested behavior needs them.
- Write comments that explain intent or a constraint. Avoid comments that repeat
  the code.

## Formatting

- Follow the language's established style guide and any formatter configuration
  present in the repository.
- Use consistent indentation, spaces, line breaks, and separation between
  declarations, following the language's conventions.
- Group imports or dependencies according to the language and project conventions.
- Break long calls and declarations across lines so each argument or item is easy
  to scan. Use trailing commas and closing delimiters as the language permits.
- Expand conditionals and loops into readable blocks when several statements or
  branches would otherwise be compressed onto one line.

## Examples

### Python

Follow PEP 8, including four-space indentation, two blank lines between top-level
functions, and `snake_case` names. Use `src/main.py` as a project example.
A multiline call puts each argument on its own line.

```python
parser.add_argument(
    "--config",
    type=Path,
    default=Path("config.json"),
    help="Run configuration file (default: config.json)",
)
```

### Shell

Quote variable expansions, use arrays for commands with variable arguments, and
separate validation from execution.

```bash
if [[ ! -f "$config_file" ]]; then
    printf 'Configuration file not found: %s\n' "$config_file" >&2
    exit 1
fi

command=(python3 "$script" --config "$config_file")
"${command[@]}"
```

## Editing and verification

- Keep changes focused on the request and preserve existing behavior unless the
  requested change requires changing it.
- Inspect the final diff for spacing, naming, duplication, and unnecessary logic.
- Run checks appropriate to the change. For formatting-only edits, confirm that
  the code still parses and its behavior is preserved.
