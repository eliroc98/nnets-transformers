/* Collapsible plot panels: remember which are open (per browser tab) and resize plots on opening. */
(function () {
  const KEY = "open-panels";
  let open;
  try { open = new Set(JSON.parse(sessionStorage.getItem(KEY) || "[]")); } catch (e) { open = new Set(); }

  // "toggle" does not bubble, so listen in the capture phase.
  document.addEventListener("toggle", function (event) {
    const panel = event.target;
    if (!panel.classList || !panel.classList.contains("plot-panel") || !panel.isConnected) return;
    if (panel.open) open.add(panel.id); else open.delete(panel.id);
    try { sessionStorage.setItem(KEY, JSON.stringify([...open])); } catch (e) { /* storage disabled */ }
    if (panel.open) window.dispatchEvent(new Event("resize"));
  }, true);

  // Switching dashboard tabs re-creates the panels closed: reopen the remembered ones once each.
  const seen = new WeakSet();
  new MutationObserver(function () {
    document.querySelectorAll(".plot-panel").forEach(function (panel) {
      if (seen.has(panel)) return;
      seen.add(panel);
      if (open.has(panel.id)) panel.open = true;
    });
  }).observe(document.documentElement, { childList: true, subtree: true });
})();
