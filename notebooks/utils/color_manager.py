import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from typing import Dict, List, Optional
import seaborn as sns  # harmless import; I don't apply seaborn styles
import re

class ColorManager:
    """
    Comprehensive color management system for energy optimization visualizations.
    Provides consistent colors, styles, and formatting for academic papers.
    """

    def __init__(self):
        # --- Core brand palette (your State Of The Nation mapping) ---
        self.brand_colors = {
            'teal_primary':   '#319795',  # State
            'coral_accent':   '#FEB2B2',  # Of
            'burgundy_deep':  '#9C4221',  # The
            'navy_foundation':'#2C5282',  # Nation
            'forest_depth':   '#2F5233',
            'warm_gold':      '#D4A574',
        }

        # --- Complementary palette for contrast and variety ---
        self.complementary_colors = {
            'vibrant_red':   '#E53E3E',
            'golden_amber':  '#D69E2E',
            'forest_green':  '#38A169',
            'royal_purple':  '#805AD5',
            'sunset_orange': '#ED8936',
            'sky_blue':      '#3182CE',
        }

        # --- Neutrals (text, spines, background) ---
        self.neutral_colors = {
            'charcoal':   '#1A202C',
            'slate_gray': '#2D3748',
            'cool_gray':  '#718096',
            'light_gray': '#A0AEC0',
            'soft_gray':  '#E2E8F0',
            'off_white':  '#F7FAFC',
        }

        # --- Derived muted variations for semantic consistency ---
        self.muted_variants = {
            # Muted versions of brand colors for subtle distinctions
            'muted_teal':       '#4A9B9D',  # Slightly darker teal
            'muted_coral':      '#E8A5A5',  # Slightly darker coral
            'muted_burgundy':   '#8A3A1D',  # Slightly darker burgundy
            'muted_navy':       '#1E3F5F',  # Slightly darker navy
            'muted_forest':     '#254229',  # Slightly darker forest
            'muted_gold':       '#C69960',  # Slightly darker gold
            
            # Light versions for shading
            'light_teal':       '#A8D5D3',  # Light teal for shading
            'light_coral':      '#FDDDD',   # Light coral for shading
            'light_gold':       '#E8C999',  # Light gold for PV shading
            'light_forest':     '#7A9B7E',  # Light forest for success shading
            'light_red':        '#F5A5A5',  # Light red for high price shading
        }

        # --- Semantic mappings for energy domain (IMPROVED: Logical color groupings) ---
        self.semantic_colors = {
            # === ENERGY GENERATION GROUP (Golden/Yellow family) ===
            'solar_pv':           self.complementary_colors['golden_amber'],    # Solar = golden
            'pv_forecast':        self.complementary_colors['golden_amber'],    # Same as solar_pv
            'generation':         self.complementary_colors['golden_amber'],    # General generation = golden
            
            # === BATTERY OPERATIONS GROUP (Distinct but related) ===
            'battery_soc':        self.complementary_colors['sky_blue'],        # Capacity = sky blue (like fuel gauge)
            'battery_charge':     self.brand_colors['forest_depth'],            # Charging = dark green (positive action)
            'battery_discharge':  self.complementary_colors['sunset_orange'],   # Discharging = orange (using energy)
            'battery_capacity':   self.neutral_colors['slate_gray'],           # Technical limit = neutral
            'battery_limits':     self.neutral_colors['cool_gray'],            # Technical limit = neutral
            'battery_soc_line':   self.neutral_colors['slate_gray'],           # SOC line = neutral

            # === GRID OPERATIONS GROUP (Red=cost, Teal=revenue) ===
            'grid_import':        self.complementary_colors['vibrant_red'],     # Import = red (cost)
            'grid_export':        self.brand_colors['teal_primary'],            # Export = teal (revenue)
            'consumption':        self.brand_colors['navy_foundation'],         # Consumption = navy blue

            # === OPTIMIZATION SCENARIOS (Maximum contrast for comparison) ===
            'original':           self.neutral_colors['slate_gray'],           # Baseline = neutral gray
            'schedule_original':  self.neutral_colors['slate_gray'],           # Same as original
            'optimized_no_batt':  self.brand_colors['teal_primary'],           # No battery = teal
            'optimized_with_batt': self.complementary_colors['sunset_orange'], # With battery = orange (high contrast)
            'schedule_optimized': self.brand_colors['teal_primary'],           # Default optimized = teal

            # === BUILDING-LEVEL SCENARIOS (Consistent with device-level) ===
            'building_original':  self.neutral_colors['slate_gray'],           # Same as original
            'building_no_batt':   self.brand_colors['teal_primary'],           # Same as no battery
            'building_with_batt': self.complementary_colors['sunset_orange'],  # Same as with battery

            # === DECENTRALIZED SCENARIOS (Aliases for consistency) ===
            'decentralized_nobatt':   self.brand_colors['teal_primary'],       # Same as no battery
            'decentralized_withbatt': self.complementary_colors['sunset_orange'], # Same as with battery

            # === DEVICE STATES GROUP ===
            'device_active':      self.brand_colors['teal_primary'],           # Active = primary brand color
            'device_inactive':    self.neutral_colors['light_gray'],          # Inactive = light gray
            'device_flexible':    self.brand_colors['teal_primary'],           # Flexible = primary brand color
            'device_continuous':  self.brand_colors['navy_foundation'],        # Continuous = navy (distinct from flexible)

            # === PRICING GROUP (Traffic light logic) ===
            'price_high':         self.complementary_colors['vibrant_red'],    # High = red (danger)
            'price_medium':       self.complementary_colors['golden_amber'],   # Medium = amber (caution)
            'price_low':          self.brand_colors['forest_depth'],           # Low = green (good)
            'high_price':         self.complementary_colors['vibrant_red'],    # Alias
            'mid_price':          self.complementary_colors['golden_amber'],   # Alias
            'low_price':          self.brand_colors['forest_depth'],           # Alias

            # === PROBABILITY & PREDICTIONS GROUP ===
            'probability_high':   self.brand_colors['forest_depth'],           # High probability = green
            'probability_low':    self.neutral_colors['soft_gray'],           # Low probability = soft gray
            'prediction_high':    self.brand_colors['forest_depth'],           # High prediction = green
            'prediction_low':     self.neutral_colors['light_gray'],          # Low prediction = light gray

            # === ECONOMIC INDICATORS ===
            'savings_positive':   self.brand_colors['forest_depth'],           # Positive savings = green
            'savings_negative':   self.complementary_colors['vibrant_red'],    # Negative savings = red

            # === STATUS INDICATORS (Standard semantic colors) ===
            'success':            self.brand_colors['forest_depth'],           # Success = green
            'warning':            self.complementary_colors['sunset_orange'],  # Warning = orange
            'error':              self.complementary_colors['vibrant_red'],    # Error = red
            'info':               self.brand_colors['teal_primary'],           # Info = primary brand

            # === TEMPORAL PERIODS GROUP (Natural color progression) ===
            'morning':            self.muted_variants['light_gold'],           # Morning = light gold
            'afternoon':          self.complementary_colors['golden_amber'],   # Afternoon = amber
            'evening':            self.brand_colors['burgundy_deep'],          # Evening = burgundy
            'night':              self.brand_colors['navy_foundation'],        # Night = navy

            # === SHADING/BACKGROUND COLORS (Subtle, non-interfering) ===
            'pv_shade':           self.muted_variants['light_gold'],           # PV hours = light gold
            'price_shade_high':   self.muted_variants['light_red'],            # High price hours = light red
            'price_shade_med':    self.muted_variants['light_gold'],           # Medium price hours = light gold
            'price_shade_low':    self.muted_variants['light_forest'],         # Low price hours = light green

            # === ALIASES FOR COMMON TERMS ===
            'import':             self.complementary_colors['vibrant_red'],    # Same as grid_import
            'export':             self.brand_colors['teal_primary'],           # Same as grid_export
            'flexible':           self.brand_colors['teal_primary'],           # Same as device_flexible
            'continuous':         self.brand_colors['navy_foundation'],        # Same as device_continuous
            'active':             self.brand_colors['teal_primary'],           # Same as device_active
            'inactive':           self.neutral_colors['light_gray'],          # Same as device_inactive
            'soc':                self.brand_colors['warm_gold'],              # Same as battery_soc
            'charge':             self.brand_colors['forest_depth'],           # Same as battery_charge
            'discharge':          self.complementary_colors['sunset_orange'],  # Same as battery_discharge
            'pv':                 self.complementary_colors['golden_amber'],   # Same as solar_pv
        }

        # --- Gradients for heatmaps / continuous scales (Using brand palette) ---
        self.gradients = {
            'battery_soc':      self._create_gradient(self.muted_variants['light_gold'], 
                                                    self.brand_colors['warm_gold'], 
                                                    self.muted_variants['muted_gold']),
            'charge_discharge': self._create_gradient(self.complementary_colors['sunset_orange'], 
                                                    self.neutral_colors['off_white'], 
                                                    self.brand_colors['forest_depth']),
            'price_range':      self._create_gradient(self.brand_colors['forest_depth'], 
                                                    self.complementary_colors['golden_amber'], 
                                                    self.complementary_colors['vibrant_red']),
            'probability':      self._create_gradient(self.neutral_colors['off_white'], 
                                                    self.brand_colors['teal_primary'], 
                                                    self.brand_colors['navy_foundation']),
            'time_of_day':      self._create_gradient(self.brand_colors['navy_foundation'], 
                                                    self.brand_colors['burgundy_deep'], 
                                                    self.complementary_colors['golden_amber'], 
                                                    self.brand_colors['navy_foundation']),
        }

        # --- Paper defaults (fonts, sizes, grid, spines, lines) ---
        self.style_params = {
            'figure_size': (10, 6),
            'dpi': 300,
            'font_family': 'DejaVu Sans',
            'font_size_small': 8,
            'font_size_medium': 10,
            'font_size_large': 12,
            'font_size_title': 14,
            'line_width': 1.5,
            'marker_size': 6,
            'grid_alpha': 0.30,
            'spine_width': 0.8,
            'tick_size': 8,
            'legend_font_size': 9,
            'tight_layout_pad': 1.5,

            # Legend placement policy (ensures legends don't overlap the data)
            'legend_place_outside': True,   # always outside by default
            'legend_side': 'top',           # 'top' or 'right'
            'legend_ncol_max': 3,
            'legend_frame_alpha': 0.10,
            'legend_border_pad': 0.4,
            'legend_labelspacing': 0.6,
            'legend_handlelength': 1.6,
        }

        # Accept users' existing names (case/underscore/hyphen insensitive) - EXPANDED
        self.alias_map = {
            # === OPTIMIZATION SCENARIOS ===
            'original':                'original',
            'baseline':                'original',
            'base':                    'original',
            'optimized':               'schedule_optimized',
            'opt':                     'schedule_optimized',
            'optimized_no_battery':    'optimized_no_batt',
            'optimized_no_batt':       'optimized_no_batt',
            'opt_no_batt':             'optimized_no_batt',
            'no_battery':              'optimized_no_batt',
            'nobatt':                  'optimized_no_batt',
            'optimized_with_battery':  'optimized_with_batt',
            'optimized_with_batt':     'optimized_with_batt',
            'opt_with_batt':           'optimized_with_batt',
            'with_battery':            'optimized_with_batt',
            'withbatt':                'optimized_with_batt',
            
            # === DECENTRALIZED SCENARIOS ===
            'decentralized_nobatt':    'decentralized_nobatt',
            'decentralized_no_batt':   'decentralized_nobatt',
            'decentralized_withbatt':  'decentralized_withbatt',
            'decentralized_with_batt': 'decentralized_withbatt',
            'decent_nobatt':           'decentralized_nobatt',
            'decent_withbatt':         'decentralized_withbatt',
            
            # === BUILDING-LEVEL SCENARIOS ===
            'building_original':       'building_original',
            'building_baseline':       'building_original',
            'building_nobatt':         'building_no_batt',
            'building_no_batt':        'building_no_batt',
            'building_no_battery':     'building_no_batt',
            'building_withbatt':       'building_with_batt',
            'building_with_batt':      'building_with_batt',
            'building_with_battery':   'building_with_batt',
            
            # === PRICING ===
            'high_price':              'price_high',
            'mid_price':               'price_medium',
            'medium_price':            'price_medium',
            'low_price':               'price_low',
            'expensive':               'price_high',
            'cheap':                   'price_low',
            
            # === BATTERY OPERATIONS ===
            'soc':                     'battery_soc',
            'state_of_charge':         'battery_soc',
            'charge':                  'battery_charge',
            'charging':                'battery_charge',
            'discharge':               'battery_discharge',
            'discharging':             'battery_discharge',
            'capacity':                'battery_capacity',
            'limits':                  'battery_limits',
            
            # === ENERGY SOURCES ===
            'pv':                      'solar_pv',
            'solar':                   'solar_pv',
            'photovoltaic':            'solar_pv',
            'pv_forecast':             'pv_forecast',
            'solar_forecast':          'pv_forecast',
            'generation':              'generation',
            'gen':                     'generation',
            
            # === GRID OPERATIONS ===
            'import':                  'grid_import',
            'grid_import':             'grid_import',
            'import_power':            'grid_import',
            'export':                  'grid_export',
            'grid_export':             'grid_export',
            'export_power':            'grid_export',
            'consumption':             'consumption',
            'demand':                  'consumption',
            'load':                    'consumption',
            
            # === DEVICE STATES ===
            'flexible':                'device_flexible',
            'flex':                    'device_flexible',
            'continuous':              'device_continuous',
            'cont':                    'device_continuous',
            'active':                  'device_active',
            'on':                      'device_active',
            'inactive':                'device_inactive',
            'off':                     'device_inactive',
            
            # === STATUS INDICATORS ===
            'success':                 'success',
            'good':                    'success',
            'positive':                'success',
            'warning':                 'warning',
            'caution':                 'warning',
            'error':                   'error',
            'bad':                     'error',
            'negative':                'error',
            'info':                    'info',
            'information':             'info',
            
            # === SHADING ===
            'pv_shade':                'pv_shade',
            'solar_shade':             'pv_shade',
            'price_shade_high':        'price_shade_high',
            'price_shade_med':         'price_shade_med',
            'price_shade_medium':      'price_shade_med',
            'price_shade_low':         'price_shade_low',
            
            # === TEMPORAL ===
            'morning':                 'morning',
            'am':                      'morning',
            'afternoon':               'afternoon',
            'pm':                      'afternoon',
            'evening':                 'evening',
            'night':                   'night',
            'nighttime':               'night',
        }

        self._setup_matplotlib_style()

    # ---------- internal helpers ----------
    def _create_gradient(self, *colors) -> List[str]:
        if len(colors) < 2:
            return list(colors)
        cmap = mcolors.LinearSegmentedColormap.from_list("custom", colors, N=256)
        return [mcolors.rgb2hex(cmap(i)) for i in np.linspace(0, 1, len(colors) * 3)]

    def _setup_matplotlib_style(self):
        plt.rcParams.update({
            'font.family': self.style_params['font_family'],
            'font.size': self.style_params['font_size_medium'],
            'axes.titlesize': self.style_params['font_size_title'],
            'axes.labelsize': self.style_params['font_size_medium'],
            'xtick.labelsize': self.style_params['font_size_small'],
            'ytick.labelsize': self.style_params['font_size_small'],
            'legend.fontsize': self.style_params['legend_font_size'],
            'figure.titlesize': self.style_params['font_size_title'],
            'figure.dpi': self.style_params['dpi'],
            'savefig.dpi': self.style_params['dpi'],
            'lines.linewidth': self.style_params['line_width'],
            'lines.markersize': self.style_params['marker_size'],
            'axes.grid': True,
            'grid.alpha': self.style_params['grid_alpha'],
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.linewidth': self.style_params['spine_width'],
            'xtick.major.size': 4,
            'ytick.major.size': 4,
            'xtick.minor.size': 2,
            'ytick.minor.size': 2,
        })

    def _color_distance(self, color1: str, color2: str) -> float:
        def hex_to_rgb(hex_color):
            hex_color = hex_color.lstrip('#')
            return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        r1, g1, b1 = hex_to_rgb(color1)
        r2, g2, b2 = hex_to_rgb(color2)
        r_diff = (r1 - r2) * 0.3
        g_diff = (g1 - g2) * 0.59
        b_diff = (b1 - b2) * 0.11
        return (r_diff**2 + g_diff**2 + b_diff**2) ** 0.5

    # ---------- public API ----------
    def get_color(self, key: str, fallback: Optional[str] = None) -> str:
        # normalize: lower, replace non-alnum with single underscore
        norm = re.sub(r'[^a-z0-9]+', '_', str(key).lower()).strip('_')
        # map through aliases if present
        mapped = self.alias_map.get(norm, norm)

        if mapped in self.semantic_colors:       return self.semantic_colors[mapped]
        if mapped in self.brand_colors:          return self.brand_colors[mapped]
        if mapped in self.complementary_colors:  return self.complementary_colors[mapped]
        if mapped in self.neutral_colors:        return self.neutral_colors[mapped]
        if mapped in self.muted_variants:        return self.muted_variants[mapped]
        return fallback if fallback is not None else self.neutral_colors['cool_gray']

    def get_color_palette(self, keys: List[str]) -> List[str]:
        return [self.get_color(k) for k in keys]

    def get_gradient(self, gradient_name: str, n_colors: Optional[int] = None) -> List[str]:
        if gradient_name not in self.gradients:
            return [self.get_color('info')] * (n_colors or 1)
        grad = self.gradients[gradient_name]
        if n_colors is None:
            return grad
        idx = np.linspace(0, len(grad) - 1, n_colors).astype(int)
        return [grad[i] for i in idx]

    def create_custom_cmap(self, gradient_name: str) -> mcolors.LinearSegmentedColormap:
        colors = self.gradients.get(gradient_name, [self.get_color('info')])
        return mcolors.LinearSegmentedColormap.from_list(gradient_name, colors)

    def get_device_colors(self, device_names: List[str], min_distance: float = 80.0) -> Dict[str, str]:
        """Get maximally distinct colors for devices from brand palette."""
        # Primary device palette using brand + complementary colors for maximum distinction
        palette = [
            self.brand_colors['teal_primary'],           # Teal
            self.complementary_colors['sunset_orange'],  # Orange  
            self.brand_colors['navy_foundation'],        # Navy
            self.complementary_colors['vibrant_red'],    # Red
            self.brand_colors['forest_depth'],           # Dark green
            self.complementary_colors['royal_purple'],   # Purple
            self.complementary_colors['golden_amber'],   # Amber
            self.complementary_colors['forest_green'],   # Bright green
            self.brand_colors['burgundy_deep'],          # Burgundy
            self.complementary_colors['sky_blue'],       # Sky blue
            self.brand_colors['warm_gold'],              # Gold
            self.muted_variants['muted_teal'],           # Muted teal
            self.muted_variants['muted_navy'],           # Muted navy
            self.muted_variants['muted_forest'],         # Muted forest
            self.muted_variants['muted_burgundy'],       # Muted burgundy
            self.muted_variants['muted_gold'],           # Muted gold
        ]
        
        result, used = {}, []
        for device in sorted(device_names):
            best = palette[0]; best_dist = -1
            for c in palette:
                if c in used: continue
                if not used:  # first device
                    best = c; break
                d = min(self._color_distance(c, u) for u in used)
                if d > best_dist:
                    best_dist = d; best = c
            result[device] = best
            used.append(best)
        return result

    def apply_to_existing_plot(self, ax_or_fig, safe_mode: bool = True):
        """
        Apply fonts, grids, spines, ticks, and tight layout to any axes/figure.
        I use this to standardize legacy plots without touching their logic.
        """
        import warnings
        try:
            axes = ax_or_fig.get_axes() if hasattr(ax_or_fig, 'get_axes') else [ax_or_fig]
            for ax in axes:
                try:
                    ax.grid(True, alpha=self.style_params['grid_alpha'])
                except Exception as e:
                    if not safe_mode: raise
                    warnings.warn(f"grid style failed: {e}")
                try:
                    for s in ax.spines.values():
                        s.set_linewidth(self.style_params['spine_width'])
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                except Exception as e:
                    if not safe_mode: raise
                    warnings.warn(f"spine style failed: {e}")
                try:
                    ax.tick_params(labelsize=self.style_params['font_size_small'])
                except Exception as e:
                    if not safe_mode: raise
                    warnings.warn(f"tick style failed: {e}")
                try:
                    if ax.get_xlabel():
                        ax.set_xlabel(ax.get_xlabel(), fontsize=self.style_params['font_size_medium'])
                    if ax.get_ylabel():
                        ax.set_ylabel(ax.get_ylabel(), fontsize=self.style_params['font_size_medium'])
                    if ax.get_title():
                        ax.set_title(ax.get_title(),
                                     fontsize=self.style_params['font_size_title'],
                                     fontweight='bold', pad=15)
                except Exception as e:
                    if not safe_mode: raise
                    warnings.warn(f"label/title style failed: {e}")
            try:
                if hasattr(ax_or_fig, 'tight_layout'):
                    ax_or_fig.tight_layout(pad=self.style_params['tight_layout_pad'])
            except Exception:
                pass
        except Exception as e:
            if not safe_mode: raise
            warnings.warn(f"apply_to_existing_plot failed: {e}")

    # --- Legend policy (ensures legends never overlap data) ---
    def _legend_ncol(self, n_labels: int) -> int:
        if n_labels <= 2:
            return 2 if self.style_params['legend_side'] == 'top' else 1
        if n_labels <= 6:
            return min(3, self.style_params['legend_ncol_max'])
        return min(4, self.style_params['legend_ncol_max'])

    def place_legend(self, ax, handles=None, labels=None, side: Optional[str] = None):
        """
        Always place legend outside (top or right). Works with twinx by passing combined handles.
        """
        side = (side or self.style_params['legend_side']).lower()
        if handles is None or labels is None:
            h, l = ax.get_legend_handles_labels()
            handles = handles or h
            labels  = labels  or l
        if not handles or not labels:
            return None

        ncol = self._legend_ncol(len(labels))
        common = dict(
            ncol=ncol,
            frameon=True, fancybox=True,
            framealpha=self.style_params['legend_frame_alpha'],
            borderaxespad=self.style_params['legend_border_pad'],
            labelspacing=self.style_params['legend_labelspacing'],
            handlelength=self.style_params['legend_handlelength'],
            fontsize=self.style_params['legend_font_size'],
        )

        if self.style_params['legend_place_outside']:
            if side == 'right':
                legend = ax.legend(handles, labels, loc='upper left',
                                   bbox_to_anchor=(1.02, 1.0), **common)
            else:  # top (default)
                legend = ax.legend(handles, labels, loc='lower center',
                                   bbox_to_anchor=(0.5, 1.18), **common)
        else:
            legend = ax.legend(handles, labels, loc='best', **common)

        try:
            ax.figure.canvas.draw_idle()
        except Exception:
            pass
        return legend

    # --- Convenience styles for common plot types (kept minimal) ---
    def style_battery_plot(self, ax, title: str = ""):
        if title:
            ax.set_title(title, fontsize=self.style_params['font_size_title'], fontweight='bold', pad=20)
        ax.set_xlabel('Hour of Day', fontsize=self.style_params['font_size_medium'])
        ax.set_ylabel('State of Charge (kWh)', fontsize=self.style_params['font_size_medium'])
        ax.grid(True, alpha=self.style_params['grid_alpha'])
        for s in ax.spines.values():
            s.set_linewidth(self.style_params['spine_width'])
        return ax

    def style_price_plot(self, ax, title: str = ""):
        if title:
            ax.set_title(title, fontsize=self.style_params['font_size_title'], fontweight='bold', pad=20)
        ax.set_xlabel('Hour of Day', fontsize=self.style_params['font_size_medium'])
        ax.set_ylabel('Price (€/kWh)', fontsize=self.style_params['font_size_medium'])
        ax.grid(True, alpha=self.style_params['grid_alpha'])
        return ax

    def style_heatmap(self, ax, title: str = "", cbar_label: str = ""):
        if title:
            ax.set_title(title, fontsize=self.style_params['font_size_title'], fontweight='bold', pad=20)
        ax.set_xlabel('Hour of Day', fontsize=self.style_params['font_size_medium'])
        ax.set_ylabel('Date', fontsize=self.style_params['font_size_medium'])
        return ax

    def save_figure(self, fig, filename: str, **kwargs):
        defaults = dict(dpi=self.style_params['dpi'], bbox_inches='tight',
                        pad_inches=0.1, facecolor='white', edgecolor='none')
        defaults.update(kwargs)
        fig.savefig(filename, **defaults)

    def print_color_reference(self):
        """Print all available colors for reference"""
        print("\n" + "="*60)
        print("COLOR MANAGER REFERENCE - SEMANTIC GROUPINGS")
        print("="*60)
        
        print("\n🎨 BRAND COLORS (Primary Palette):")
        for name, color in self.brand_colors.items():
            print(f"  {name:20} → {color}")
            
        print("\n🌈 COMPLEMENTARY COLORS:")
        for name, color in self.complementary_colors.items():
            print(f"  {name:20} → {color}")
            
        print("\n⚫ NEUTRAL COLORS:")
        for name, color in self.neutral_colors.items():
            print(f"  {name:20} → {color}")

        print("\n🎯 MUTED VARIANTS:")
        for name, color in self.muted_variants.items():
            print(f"  {name:20} → {color}")
            
        print("\n" + "="*60)
        print("SEMANTIC COLOR GROUPS")
        print("="*60)
        
        # Group semantic colors by category
        groups = {
            "⚡ ENERGY GENERATION": ['solar_pv', 'pv_forecast', 'generation'],
            "🔋 BATTERY OPERATIONS": ['battery_soc', 'battery_charge', 'battery_discharge', 'battery_capacity', 'battery_limits'],
            "🏭 GRID OPERATIONS": ['grid_import', 'grid_export', 'consumption'],
            "📊 OPTIMIZATION SCENARIOS": ['original', 'optimized_no_batt', 'optimized_with_batt', 'building_original', 'building_no_batt', 'building_with_batt'],
            "💰 PRICING": ['price_high', 'price_medium', 'price_low'],
            "🎛️ DEVICE STATES": ['device_active', 'device_inactive', 'device_flexible', 'device_continuous'],
            "✅ STATUS INDICATORS": ['success', 'warning', 'error', 'info'],
            "🕐 TEMPORAL PERIODS": ['morning', 'afternoon', 'evening', 'night'],
            "🎨 SHADING COLORS": ['pv_shade', 'price_shade_high', 'price_shade_med', 'price_shade_low'],
        }
        
        for group_name, keys in groups.items():
            print(f"\n{group_name}:")
            for key in keys:
                if key in self.semantic_colors:
                    color = self.semantic_colors[key]
                    print(f"  {key:20} → {color}")
            
        print("\n📗 KEY COMPARISON PAIRS (High Contrast):")
        critical_pairs = [
            ('optimized_no_batt', 'optimized_with_batt'),
            ('building_no_batt', 'building_with_batt'),
            ('battery_charge', 'battery_discharge'),
            ('grid_import', 'grid_export'),
            ('price_high', 'price_low'),
        ]
        for color1_key, color2_key in critical_pairs:
            color1 = self.get_color(color1_key)
            color2 = self.get_color(color2_key)
            distance = self._color_distance(color1, color2)
            print(f"  {color1_key:20} vs {color2_key:20} → Distance: {distance:5.1f}")
            
        print("\n" + "="*60)
        
    def validate_color_distinctions(self, min_distance: float = 50.0):
        """Validate that key color pairs have sufficient distinction"""
        critical_pairs = [
            ('optimized_no_batt', 'optimized_with_batt'),
            ('building_no_batt', 'building_with_batt'),
            ('battery_charge', 'battery_discharge'),
            ('grid_import', 'grid_export'),
            ('price_high', 'price_low'),
            ('device_flexible', 'device_continuous'),
            ('solar_pv', 'battery_soc'),
        ]
        
        print("\n🔍 COLOR DISTINCTION VALIDATION:")
        print(f"Minimum required distance: {min_distance}")
        print("-" * 50)
        
        all_good = True
        for color1_key, color2_key in critical_pairs:
            color1 = self.get_color(color1_key)
            color2 = self.get_color(color2_key)
            distance = self._color_distance(color1, color2)
            status = "✅ GOOD" if distance >= min_distance else "⚠️  NEEDS IMPROVEMENT"
            if distance < min_distance:
                all_good = False
            print(f"{color1_key:20} vs {color2_key:20} → {distance:5.1f} {status}")
            
        print("-" * 50)
        if all_good:
            print("✅ All critical color pairs have sufficient contrast!")
        else:
            print("⚠️  Some color pairs may need better distinction.")

# Global instance (import this in plots)
g_color_mgr = ColorManager()

# ========================
# EXAMPLE USAGE FUNCTIONS
# ========================

def plot_battery_state_example():
    """Example of battery state visualization using ColorManager."""
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10))
    
    # Sample data
    hours = np.arange(24)
    soc = 50 + 30 * np.sin(hours * np.pi / 12)
    charge = np.maximum(0, 5 * np.sin(hours * np.pi / 6))
    discharge = np.maximum(0, -3 * np.sin(hours * np.pi / 8 + np.pi))
    
    # SOC plot
    ax1.fill_between(hours, soc, alpha=0.7, 
                     color=g_color_mgr.get_color('battery_soc'), 
                     label='Battery SOC')
    ax1.axhline(y=20, color=g_color_mgr.get_color('battery_limits'), 
                linestyle='--', alpha=0.7, label='Min SOC')
    ax1.axhline(y=80, color=g_color_mgr.get_color('battery_limits'), 
                linestyle='--', alpha=0.7, label='Max SOC')
    g_color_mgr.style_battery_plot(ax1, "Battery State of Charge")
    ax1.legend()
    
    # Charge/Discharge plot
    ax2.bar(hours, charge, alpha=0.8, 
            color=g_color_mgr.get_color('battery_charge'), 
            label='Charge (kW)')
    ax2.bar(hours, -discharge, alpha=0.8, 
            color=g_color_mgr.get_color('battery_discharge'), 
            label='Discharge (kW)')
    ax2.set_title('Battery Charge/Discharge', fontsize=g_color_mgr.style_params['font_size_title'])
    ax2.set_ylabel('Power (kW)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Heatmap example
    data = np.random.rand(7, 24) * 100  # 7 days, 24 hours
    im = ax3.imshow(data, aspect='auto', cmap=g_color_mgr.create_custom_cmap('battery_soc'))
    g_color_mgr.style_heatmap(ax3, "Weekly Battery SOC Pattern")
    cbar = plt.colorbar(im, ax=ax3)
    cbar.set_label('SOC (%)', fontsize=g_color_mgr.style_params['font_size_medium'])
    
    plt.tight_layout(pad=g_color_mgr.style_params['tight_layout_pad'])
    return fig

def plot_device_schedule_example():
    """Example of device scheduling visualization with improved color separation."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Device schedules with better color separation
    devices = ['dishwasher', 'ev', 'heat_pump', 'washing_machine']
    device_colors = g_color_mgr.get_device_colors(devices)
    
    print("Device color assignments:")
    for device, color in device_colors.items():
        print(f"  {device}: {color}")
    
    hours = np.arange(24)
    for i, device in enumerate(devices):
        # Generate sample schedule data
        schedule = np.zeros(24)
        start = np.random.randint(0, 20)
        duration = np.random.randint(2, 6)
        schedule[start:start+duration] = np.random.uniform(0.5, 2.0)
        
        ax1.plot(hours, schedule, linewidth=2.5, 
                color=device_colors[device], label=device.replace('_', ' ').title())
    
    ax1.set_title('Device Scheduling Example', fontsize=g_color_mgr.style_params['font_size_title'])
    ax1.set_xlabel('Hour of Day')
    ax1.set_ylabel('Power (kW)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Probability distribution with gradient
    probability = np.random.beta(2, 5, 24)  # Sample probability distribution
    probability = probability / np.sum(probability)
    
    bars = ax2.bar(hours, probability, alpha=0.8,
                   color=g_color_mgr.get_gradient('probability', 24))
    ax2.set_title('Device Usage Probability Distribution')
    ax2.set_xlabel('Hour of Day')
    ax2.set_ylabel('Probability')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout(pad=g_color_mgr.style_params['tight_layout_pad'])
    return fig

def plot_optimization_comparison_example():
    """Example showing optimization scenario comparisons with semantic colors."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    hours = np.arange(24)
    
    # Energy flows comparison
    scenarios = ['original', 'optimized_no_batt', 'optimized_with_batt']
    for scenario in scenarios:
        # Generate sample data
        base_consumption = 2 + np.sin(hours * np.pi / 12) + 0.5 * np.random.randn(24)
        
        ax1.plot(hours, base_consumption, linewidth=2.5, 
                color=g_color_mgr.get_color(scenario), 
                label=scenario.replace('_', ' ').title())
    
    ax1.set_title('Optimization Scenarios Comparison', fontsize=g_color_mgr.style_params['font_size_title'])
    ax1.set_xlabel('Hour of Day')
    ax1.set_ylabel('Energy (kWh)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Price and energy source visualization
    pv_generation = np.maximum(0, 3 * np.sin((hours - 6) * np.pi / 12))
    prices = 0.2 + 0.1 * np.sin((hours - 18) * np.pi / 12) + 0.05 * np.random.randn(24)
    
    ax2_twin = ax2.twinx()
    
    # PV generation
    ax2.fill_between(hours, pv_generation, alpha=0.7, 
                     color=g_color_mgr.get_color('solar_pv'), 
                     label='PV Generation')
    
    # Price line
    ax2_twin.plot(hours, prices, linewidth=2, 
                  color=g_color_mgr.get_color('price_high'), 
                  label='Electricity Price')
    
    ax2.set_title('PV Generation and Price Profile')
    ax2.set_xlabel('Hour of Day')
    ax2.set_ylabel('PV Generation (kW)', color=g_color_mgr.get_color('solar_pv'))
    ax2_twin.set_ylabel('Price (€/kWh)', color=g_color_mgr.get_color('price_high'))
    
    # Combine legends
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc='upper right')
    
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout(pad=g_color_mgr.style_params['tight_layout_pad'])
    return fig

def demonstrate_existing_plot_upgrade():
    """Show how to upgrade existing plots with minimal changes."""
    # Create a basic matplotlib plot (simulating existing code)
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Simulate existing plotting code with default colors
    devices = ['dishwasher', 'washing_machine', 'ev', 'heat_pump']
    hours = np.arange(24)
    
    # Old way - matplotlib default colors (would be visually similar)
    for i, device in enumerate(devices):
        consumption = np.random.uniform(0, 2, 24)
        consumption[np.random.randint(0, 20):np.random.randint(0, 20)+4] = np.random.uniform(1, 3, 4)
        ax.plot(hours, consumption, label=device.replace('_', ' ').title(), linewidth=2)
    
    ax.set_title('Before: Default Matplotlib Colors')
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('Power (kW)')
    ax.legend()
    
    # NOW UPGRADE WITH JUST TWO LINES:
    # 1. Get better colors
    device_colors = g_color_mgr.get_device_colors(devices)
    
    # 2. Update the plot colors
    for line, (device, color) in zip(ax.get_lines(), device_colors.items()):
        line.set_color(color)
    
    # 3. Apply styling (optional but recommended)
    g_color_mgr.apply_to_existing_plot(ax)
    ax.set_title('After: ColorManager with Semantic Colors & High Contrast')
    
    return fig


if __name__ == "__main__":
    # Print color reference
    g_color_mgr.print_color_reference()
    
    # Validate color distinctions
    g_color_mgr.validate_color_distinctions()
    
    # Create example plots
    battery_fig = plot_battery_state_example()
    device_fig = plot_device_schedule_example()
    optimization_fig = plot_optimization_comparison_example()
    upgrade_fig = demonstrate_existing_plot_upgrade()
    
    # Save with consistent settings
    g_color_mgr.save_figure(battery_fig, 'battery_example_semantic.png')
    g_color_mgr.save_figure(device_fig, 'device_example_semantic.png')
    g_color_mgr.save_figure(optimization_fig, 'optimization_comparison_semantic.png')
    g_color_mgr.save_figure(upgrade_fig, 'plot_upgrade_semantic.png')
    
    plt.show()