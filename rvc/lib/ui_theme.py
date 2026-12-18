"""Rei Ayanami inspired theme for the AsukaRVC Gradio web UI.

A clean white interface with silver-blue lines and a crimson accent. The UI is
always light: the dark variants of every colour are set to the same values, and
the page's own dark-mode switch is turned off, so a browser that prefers dark
still gets a white background.
"""

import gradio as gr

# Light palette. Every entry is applied to both the light and the "_dark" variable.
_PALETTE = dict(
    body_background_fill="#ffffff",
    background_fill_primary="#ffffff",
    background_fill_secondary="#f6f8fc",
    block_background_fill="#ffffff",
    block_border_color="#d9dfeb",
    block_label_background_fill="#f3f6fb",
    block_label_text_color="#4a5b78",
    block_title_text_color="#4a5b78",
    body_text_color="#1f2430",
    body_text_color_subdued="#5d6b85",
    border_color_primary="#c5cfe0",
    input_background_fill="#ffffff",
    input_border_color="#cfd7e6",
    panel_background_fill="#ffffff",
    button_primary_background_fill="#c8102e",
    button_primary_background_fill_hover="#a00b24",
    button_primary_text_color="#ffffff",
    slider_color="#c8102e",
    table_even_background_fill="#ffffff",
    table_odd_background_fill="#f6f8fc",
)


def rei_theme():
    """Base Gradio theme with a white background in light and dark mode alike."""
    values = {}
    for key, value in _PALETTE.items():
        values[key] = value
        values[key + "_dark"] = value
    return gr.themes.Base(primary_hue="red", neutral_hue="slate").set(**values)


REI_CSS = """
:root, .dark, :root[data-theme="dark"] {
    color-scheme: light;
}

body, .gradio-container {
    background: #ffffff !important;
    color: #1f2430;
}

.gradio-container {
    max-width: 1280px !important;
}

/* Banner image sits in a rounded frame with a thin crimson accent line. */
.gradio-container img[alt="AsukaRVC"] {
    display: block;
    margin: 12px auto 4px;
    max-height: 120px;
    border-radius: 14px;
    border-bottom: 3px solid #c8102e;
}

/* Tabs: crimson marker on the selected tab. */
.tab-nav button {
    font-weight: 600;
    letter-spacing: 0.02em;
}

.tab-nav button.selected {
    color: #c8102e !important;
    border-bottom: 2px solid #c8102e !important;
}

/* Blocks get a soft silver-blue shadow. */
.block {
    box-shadow: 0 1px 3px rgba(60, 80, 120, 0.08);
}

.label-wrap span {
    color: #4a5b78;
}
"""

# Gradio adds a "dark" class to <body> when the browser prefers dark. Keep it off.
# Used with app.load(..., _js=FORCE_LIGHT_JS) in demo.py.
FORCE_LIGHT_JS = """() => {
    const light = () => document.body.classList.remove('dark');
    light();
    new MutationObserver(light).observe(document.body, {attributes: true, attributeFilter: ['class']});
}"""


def blocks_kwargs():
    """Keyword arguments for gr.Blocks."""
    return dict(theme=rei_theme(), css=REI_CSS)
