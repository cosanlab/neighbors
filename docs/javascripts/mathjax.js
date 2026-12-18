window.MathJax = {
  loader: { load: ["[tex]/boldsymbol"] },
  tex: {
    packages: { "[+]": ["boldsymbol"] },
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex",
  },
};

// MathJax typesets the page it was loaded on by itself, as the last step of its
// startup. This handler is for pages swapped in afterwards without a full reload
// (Material's instant navigation), which MathJax does not know about.
//
// It must not run for the first page. document$ fires for it before MathJax has
// finished starting up, when MathJax.startup.output does not exist yet; and
// typesetting that page a second time renders every equation twice, because the
// second pass also picks up the MathML that the first one adds for screen readers.
let isFirstPage = true;
document$.subscribe(() => {
  if (isFirstPage) {
    isFirstPage = false;
    return;
  }
  MathJax.startup.promise.then(() => {
    MathJax.startup.output.clearCache();
    MathJax.typesetClear();
    MathJax.texReset();
    MathJax.typesetPromise();
  });
});
