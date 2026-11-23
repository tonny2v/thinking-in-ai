// 全书公式渲染：正文用 \( … \) 写行内公式，\[ … \] 写独立公式（LaTeX 语法），由 KaTeX 在页面加载后渲染。
document.addEventListener("DOMContentLoaded", function () {
  renderMathInElement(document.body, {
    delimiters: [
      { left: "\\[", right: "\\]", display: true },
      { left: "\\(", right: "\\)", display: false }
    ],
    ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code"],
    throwOnError: false
  });
});
