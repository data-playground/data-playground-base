# domains/ conventions

Loaded when working under `domains/`. Root rules in `/CLAUDE.md` still apply.

## Structure
```
domains/<name>/
  models.py            ORM + Pydantic classes for this domain only
  routers/<file>.py    <= 300 lines each
  templates/<page>.html, templates/partials/<fragment>.html
  static/css, static/js    served at /static/<name>/...
```
Omit folders a domain does not need; do not create empty placeholders.

## Models
- Inherit `core.base_model.Base`. Never import another domain's `models.py`;
  link across domains with string names in `relationship("ClassName", ...)`.
- Enums: PascalCase class, UPPER_SNAKE members. Columns use
  `Enum(X, values_callable=lambda x: [e.value for e in x])`.
- Put the *why* in the class docstring. `scripts/gen_schema_knowledge.py` copies it
  into `knowledge/schema/`, so a good docstring is the documentation.
- Schema change means an Alembic migration. A model edit alone does not touch the DB.

## Routers
- Literal-path routes must be registered before parametric `/{id}` routes. When a
  domain splits routers across files, check shadowing and the order in `main.py`.
- After adding or splitting a router, confirm it is registered in `main.py`.

## Templates and static
- Call `templates.TemplateResponse("name.html", ...)` with the bare filename.
- Partials start with a comment: which endpoint returns it, expected context
  variables, and where it is swapped in.
- Use the shared `#toast` / `showToast()` from `base.js`. Do not define a local variant.
- Do not re-declare `setTheme()` / `toggleSidebar()`; they live in `base.js`.
- An inline style repeated 3+ times, or matching a `base.css` primitive, becomes a class.

## Before writing new code
Check `shared/` / `base.css` / `base.js`, then the same domain, then another domain's
equivalent (match the shape, do not import it).
