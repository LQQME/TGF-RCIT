# Contributing

Thank you for improving TGF-RCIT. Please keep contributions focused and reproducible.

## Development Setup

```bash
pip install -r requirements.txt
pip install -e ".[dev]"
```

## Pull Request Checklist

- Keep model changes linked to a config update or documentation note.
- Avoid committing private clinical data, checkpoints, or generated experiment outputs.
- Include a short description of the affected module and expected behavior.
- Run formatting and linting when possible:

```bash
ruff check .
```
