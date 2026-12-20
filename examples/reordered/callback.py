"""Reordering the configuration affects only subsequent projections."""

import pandas as pd

from features import pack
from training import fit_cost_model


model = fit_cost_model()
request = pd.DataFrame({"labor_hours": [2], "machine_hours": [8]})
cols = ["labor_hours", "machine_hours"]
before = pack(request, cols)

reorder = cols.reverse
reorder()
after = pack(request, cols)

print(model.predict(before))
print(model.predict(after))
print(model.predict(after[:, [1, 0]]))
