"""One framework under every chart: ``Chart``, the house style and the parts that charts share.

To add a chart, see docs/design/charts.md. Matplotlib is slow to load, so nothing here imports it
until a chart is drawn. Only ``options.py`` may be imported at the top of a file that draws nothing.
"""
