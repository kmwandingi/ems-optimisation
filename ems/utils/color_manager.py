# color_manager.py
# Minimal color manager for plotting functionality
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

class ColorManager:
    """Minimal color manager for EMS plots"""

    def __init__(self):
        self.colors = {
            'price_high': '#d62728',
            'price_medium': '#ff7f0e',
            'price_shade_high': '#ffcccc',
            'battery_soc': '#1f77b4',
            'battery_charge': '#2ca02c',
            'battery_discharge': '#ff7f0e',
            'device_active': '#9467bd',
            'forest_green': '#228b22',
            'warning': '#ff7f0e',
            'royal_purple': '#663399',
            'cool_gray': '#808080',
            'charcoal': '#36454f',
            'success': '#2ca02c',
            'error': '#d62728',
            'info': '#1f77b4',
            'soft_gray': '#d3d3d3',
            'off_white': '#f8f8f8'
        }

        self.style_params = {
            'line_width': 2.5,
            'font_size_small': 9,
            'font_size_medium': 11,
            'font_size_title': 14,
            'legend_font_size': 10
        }

    def get_color(self, name):
        """Get color by name"""
        return self.colors.get(name, '#000000')

    def create_custom_cmap(self, name='probability'):
        """Create custom colormap"""
        if name == 'probability':
            colors = ['#ffffff', '#e6f2ff', '#99ccff', '#3399ff', '#0066cc', '#003d7a']
            return LinearSegmentedColormap.from_list('probability', colors)
        return 'viridis'

    def _setup_matplotlib_style(self):
        """Setup matplotlib style"""
        plt.style.use('seaborn-v0_8-whitegrid')

    def apply_to_existing_plot(self, ax, safe_mode=True):
        """Apply styling to existing plot"""
        ax.grid(True, alpha=0.3)
        ax.set_facecolor(self.colors['off_white'])

    def save_figure_multiple_formats(self, fig, base_filename, formats=['png', 'svg', 'pdf']):
        """Save figure in multiple formats"""
        for fmt in formats:
            filename = f"{base_filename}.{fmt}"
            if fmt == 'png':
                fig.savefig(filename, dpi=300, bbox_inches='tight')
            else:
                fig.savefig(filename, bbox_inches='tight')

# Global instance
g_color_mgr = ColorManager()
