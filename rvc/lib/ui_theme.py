"""Rei Ayanami inspired theme for the AsukaRVC Gradio web UI.

Palette idea: pale silver-blue hair, a white plugsuit tone and a crimson eye accent.
Colours are set as CSS variables so the same theme works in light and dark mode.
"""

import gradio as gr


def rei_theme():
    """Base Gradio theme. The visual identity comes from REI_CSS."""
    return gr.themes.Base(primary_hue="red", neutral_hue="slate")


REI_CSS = """
:root {
    --body-background-fill: #f3f5fb;
    --block-background-fill: #ffffff;
    --block-border-color: #d3dae8;
    --block-label-background-fill: #eef2fa;
    --body-text-color: #262b38;
    --input-background-fill: #fbfcff;
    --button-primary-background-fill: #c8102e;
    --button-primary-background-fill-hover: #a00b24;
    --button-primary-text-color: #ffffff;
    --slider-color: #c8102e;
    --border-color-primary: #9fb3d1;
}

.dark, :root[data-theme="dark"] {
    --body-background-fill: #141823;
    --block-background-fill: #1d2331;
    --block-border-color: #2f3a52;
    --block-label-background-fill: #232b3d;
    --body-text-color: #e3e8f4;
    --input-background-fill: #181e2b;
    --button-primary-background-fill: #d7263d;
    --button-primary-background-fill-hover: #ea4a5e;
    --slider-color: #d7263d;
    --border-color-primary: #8da4c8;
}

body, .gradio-container {
    background: linear-gradient(160deg, #f3f5fb 0%, #e3e9f5 100%) !important;
}

.dark body, .dark .gradio-container {
    background: linear-gradient(160deg, #141823 0%, #0e1119 100%) !important;
}

.gradio-container {
    max-width: 1280px !important;
}

/* Banner image sits in a rounded frame with a thin crimson accent line. */
.gradio-container img[alt="AsukaAISuite"] {
    display: block;
    margin: 12px auto 4px;
    max-height: 120px;
    border-radius: 14px;
    border-bottom: 3px solid #c8102e;
}

/* Tabs: silver underline, crimson marker on the selected tab. */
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

.dark .block {
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.4);
}

/* Accordion headers use the silver-blue tone. */
.label-wrap span {
    color: #4a5b78;
}

.dark .label-wrap span {
    color: #b7c6e2;
}
"""
