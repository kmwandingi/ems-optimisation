import numpy as np

###########################################################
#                   GlobalConnectionLayer
###########################################################


class GlobalConnectionLayer:
    """
    Centralized building-level load coordinator.

    In the centralized optimization (optimize_phases_centralized), this layer
    provides the maximum building load constraint. All scheduling logic is
    handled directly by the optimizer's MILP formulation.

    Properties used by optimizer:
    - max_building_load: Maximum total building load capacity (kW)
    """

    def __init__(self, max_building_load: float, total_hours: int, export_price: float = 0.0):
        """
        Initialize the global connection layer.

        Args:
            max_building_load: Maximum building load capacity in kW
            total_hours: Number of hours in optimization horizon (typically 24)
            export_price: Price for exporting energy to grid (€/kWh)
        """
        self.max_building_load = max_building_load
        self.total_hours = total_hours
        self.export_price = export_price

        # These attributes may be referenced by legacy code but are not used
        # by the centralized optimizer
        self.hourly_load = np.zeros(total_hours)
        self.limit_hits = []
        self.devices = []
        self.load_history = []
        self.price_data = None
