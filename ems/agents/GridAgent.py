from typing import Any
from ems.utils.config import GRID_PARAMS

###########################################################
#                   GridAgent
###########################################################


class GridAgent:
    def __init__(self, params: dict[str, Any] | None = None):
        if params is None:
            params = GRID_PARAMS

        # Prices: guarantee sensible fallbacks
        self.import_price = float(params.get("import_price", GRID_PARAMS.get("import_price", 0.25)))
        export_default = params.get("export_price", GRID_PARAMS.get("export_price", self.import_price * 0.2))
        self.export_price = float(min(self.import_price, export_default))
        self.export_price_factor = params.get("export_price_factor", GRID_PARAMS.get("export_price_factor", 0.9))

        # Capacity limits: ensure finite, positive bounds
        max_import = params.get("max_import", GRID_PARAMS.get("max_import", None))
        if not isinstance(max_import, (int, float)) or max_import <= 0:
            max_import = 15.0
        self.max_import = float(max_import)

        max_export = params.get("max_export", GRID_PARAMS.get("max_export", None))
        if not isinstance(max_export, (int, float)) or max_export <= 0:
            max_export = min(self.max_import, 15.0)
        self.max_export = float(max_export)
