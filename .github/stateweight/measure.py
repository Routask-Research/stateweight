"""The demo's ten turns, for this repository's own pull request check. The model is a fake: no key, no cost."""
import sys

sys.path.insert(0, "examples")
import bookshop  # noqa: E402

from stateweight import weigh  # noqa: E402

with weigh(bookshop.build(), outputs=["answer", "handled"], name="Bookshop") as app:
    bookshop.run(app)
    app.report("stateweight-report", root=".")
