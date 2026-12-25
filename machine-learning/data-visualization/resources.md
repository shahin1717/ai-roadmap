# Resources: Data Visualization

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Claus O. Wilke, *Fundamentals of Data Visualization* ([free from the author](https://clauswilke.com/dataviz/)) | chapters 5 to 10 (amounts, distributions, proportions), 16 (uncertainty), 17 (proportional ink), 18 (overlapping points), 19 (colour pitfalls), 21 (multi-panel figures) | Most of this topic |
| Kieran Healy, *Data Visualization: A Practical Introduction* ([free online](https://socviz.co/)) | [chapter 1, Look at Data](https://socviz.co/01-look-at-data.html) | Why to plot, and what perception has to do with it (the book's code is in R) |
| Jeffrey Heer and Michael Bostock, *Crowdsourcing Graphical Perception* (2010, [authors' copy](https://idl.cs.washington.edu/files/2010-MTurk-CHI.pdf)) | the first experiment, parts A and B | How accurately people read position, length, angle and area |

## Original papers

These are listed by citation only.

- F. J. Anscombe, "Graphs in Statistical Analysis", *The American Statistician* 27(1), 1973.
- William S. Cleveland and Robert McGill, "Graphical Perception: Theory, Experimentation, and Application to the Development of Graphical Methods", *Journal of the American Statistical Association* 79(387), 1984.
- E. H. Simpson, "The Interpretation of Interaction in Contingency Tables", *Journal of the Royal Statistical Society, Series B* 13(2), 1951.

## Colour and access

- National Eye Institute: [colour vision deficiency](https://www.nei.nih.gov/eye-health-information/eye-conditions-and-diseases/color-blindness).
- Masataka Okabe and Kei Ito, [Color Universal Design](https://jfly.uni-koeln.de/color/): a colour-blind-safe set of colours and how to use it.
- [ColorBrewer](https://colorbrewer2.org/): sequential, diverging and categorical palettes.
- W3C: [text descriptions for complex images](https://www.w3.org/WAI/tutorials/images/complex/) such as charts.

## Look up

- Matplotlib: [quick start](https://matplotlib.org/stable/users/explain/quick_start.html), [axes](https://matplotlib.org/stable/users/explain/axes/index.html), [annotations](https://matplotlib.org/stable/users/explain/text/annotations.html), [colour maps](https://matplotlib.org/stable/users/explain/colors/colormaps.html), [`savefig`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.savefig.html), [`ecdf`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.ecdf.html), [`hexbin`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.hexbin.html).
- seaborn: [visualizing distributions](https://seaborn.pydata.org/tutorial/distributions.html).
- NumPy: [`histogram_bin_edges`](https://numpy.org/doc/stable/reference/generated/numpy.histogram_bin_edges.html), with the rules behind `bins="auto"`.
- scikit-learn: [visualizations](https://scikit-learn.org/stable/visualizations.html) for model results.

## Try

- Data to Viz: [a collection of common chart pitfalls](https://www.data-to-viz.com/caveats.html).
- [Matplotlib gallery](https://matplotlib.org/stable/gallery/index.html): find a picture close to what you want and read its code.

## Where this topic is used later

- [Imbalanced data](../imbalanced-data/README.md)
- [Explainability and error analysis](../explainability-and-error-analysis/README.md)
- [Dimensionality reduction](../dimensionality-reduction/README.md)
- [Review and project](../review-and-project/README.md)
