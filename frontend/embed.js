(function () {
  const script = document.currentScript;
  if (!script || !script.src) {
    console.error("LeadHive widget embed script must be loaded from a script URL.");
    return;
  }

  function mountWidget() {
    if (document.getElementById("leadhive-widget-frame")) return;

    const frame = document.createElement("iframe");
    frame.id = "leadhive-widget-frame";
    frame.title = "Tanveer Associates chat assistant";
    frame.src = new URL("./", script.src).href;
    frame.setAttribute("scrolling", "no");
    frame.style.cssText = [
      "position:fixed",
      "right:0",
      "bottom:0",
      "width:116px",
      "height:min(260px, 100vh)",
      "border:0",
      "background:transparent",
      "z-index:2147483647"
    ].join(";");

    window.addEventListener("message", function (event) {
      if (event.source !== frame.contentWindow) return;
      if (!event.data || event.data.type !== "leadhive-widget-state") return;

      frame.style.width = event.data.open ? "min(420px, 100vw)" : "116px";
      frame.style.height = event.data.open ? "min(720px, 100vh)" : "min(260px, 100vh)";
    });

    document.body.appendChild(frame);
  }

  if (document.body) {
    mountWidget();
  } else {
    document.addEventListener("DOMContentLoaded", mountWidget, { once: true });
  }
})();
