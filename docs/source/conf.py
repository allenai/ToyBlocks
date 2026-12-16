project = 'ToyBlocks'
copyright = '2026, Allen AI'
author = 'Allen AI'
extensions = [
  "myst_parser",
  "sphinx_copybutton"
]
templates_path = ['_templates']
exclude_patterns = ['_redirects']
html_theme = "pydata_sphinx_theme"
html_static_path = ['_static']
# old guide paths the project website links to: redirect pages copied as is
html_extra_path = ['_redirects']
html_theme_options = {
  "show_nav_level": 2,
  # version switcher: website/versions.json lists these docs and the Isaac Sim 5.1 docs
  # (built from the isaac5.1 tag by .github/workflows/docs.yaml)
  "switcher": {
    "json_url": "https://allenai.github.io/ToyBlocks/versions.json",
    "version_match": "isaac6.1",
  },
  "navbar_end": ["version-switcher", "theme-switcher", "navbar-icon-links"],
  "icon_links": [
    {
      "name": "GitHub",
      "url": "https://github.com/allenai/ToyBlocks",
      "icon": "fa-brands fa-github",
    }
  ],
}

# myst markdown extensions
myst_enable_extensions = ["colon_fence", "substitution"]
myst_heading_anchors = 2
myst_substitutions = {"rtd": "[Read the Docs](https://readthedocs.org/)"}